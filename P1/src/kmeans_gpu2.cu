#include <float.h>
#include <stdio.h>
#include <exception>

#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/copy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/discard_iterator.h>

#include "kmeans_gpu2.h"
#include "kmeans_cpu.h"
#include "timer.h"

#define BLOCK_SIZE 256

static int cudaCheck(cudaError_t err, const char* what)
{
    if (err != cudaSuccess) {
        printf("Blad CUDA przy \"%s\": %s\n", what, cudaGetErrorString(err));
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Kernel 1: przypisanie punktow do najblizszego centroidu.
// Jeden watek = jeden punkt. Centroidy w pamieci wspoldzielonej (k * d double).
// Licznik zmian: __syncthreads_count zlicza w bloku watki, ktorych punkt
// zmienil klaster, a watek 0 dodaje te liczbe do globalnego licznika.
// ---------------------------------------------------------------------------
__global__ void assignLabelsKernel(const double* points, const double* centroids,
                                   int* labels, int* changed, int N, int d, int k)
{
    extern __shared__ double sCentroids[];

    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        sCentroids[t] = centroids[t];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int myChange = 0;   // 1, jesli punkt tego watku zmienil klaster

    // Bez "return" dla i >= N: __syncthreads_count ponizej musza wywolac
    // wszystkie watki bloku.
    if (i < N) {
        int    best     = 0;
        double bestDist = DBL_MAX;

        for (int c = 0; c < k; c++) {
            double dist = 0.0;
            for (int j = 0; j < d; j++) {
                double diff = points[(size_t)j * N + i] - sCentroids[j * k + c];
                dist += diff * diff;
            }
            if (dist < bestDist) {
                bestDist = dist;
                best     = c;
            }
        }

        if (labels[i] != best) {
            labels[i] = best;
            myChange  = 1;
        }
    }

    // Bariera, ktora dodatkowo zwraca, u ilu watkow bloku myChange != 0.
    int blockChanges = __syncthreads_count(myChange);

    if (threadIdx.x == 0 && blockChanges > 0) {
        atomicAdd(changed, blockChanges);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: nowe centroidy z wynikow reduce_by_key.
// reduce_by_key zwraca m <= k niepustych klastrow, na pozycjach p = 0 .. m-1:
//   clusterIds[p]          - numer klastra
//   clusterCounts[p]       - liczba jego punktow
//   clusterSums[j * k + p] - suma wspolrzednej j jego punktow
// Watek t = j * k + p liczy jedna wspolrzedna jednego centroidu.
// Zapis idzie pod numer klastra (clusterIds[p]), a nie pod pozycje p,
// bo puste klastry nie wystepuja w wyniku i przesuwaja pozycje.
// ---------------------------------------------------------------------------
__global__ void updateCentroidsKernel(const int* clusterIds, const int* clusterCounts,
                                      const double* clusterSums, int m,
                                      double* centroids, int d, int k)
{
    int t = threadIdx.x;
    if (t >= k * d) {
        return;
    }

    int j = t / k;      // wspolrzedna
    int p = t % k;      // pozycja w wyniku reduce_by_key
    if (p >= m) {
        return;         // takiej pozycji nie ma (sa puste klastry)
    }

    int c = clusterIds[p];
    centroids[j * k + c] = clusterSums[j * k + p] / clusterCounts[p];
}

int kmeansGpu2(const Dataset* data, double* centroids, int* labels, int* iterations)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    const size_t pointsBytes    = (size_t)N * d * sizeof(double);
    const size_t centroidsBytes = (size_t)k * d * sizeof(double);
    const size_t labelsBytes    = (size_t)N * sizeof(int);

    const int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    double* d_points    = NULL;
    double* d_centroids = NULL;
    int*    d_labels    = NULL;
    int*    d_changed   = NULL;

    // Bufory Thrusta. Tworzymy je tu puste, a rozmiar nadajemy pozniej,
    // raz przed petla (goto nie moze przeskoczyc ich utworzenia).
    thrust::device_vector<int>    keys;           // N: kopia etykiet, sortowana
    thrust::device_vector<int>    idx;            // N: numery punktow, sortowane razem z keys
    thrust::device_vector<int>    clusterIds;     // k: numery niepustych klastrow
    thrust::device_vector<int>    clusterCounts;  // k: ich licznosci
    thrust::device_vector<double> clusterSums;    // k * d: ich sumy, uklad [j * k + p]

    cudaEvent_t evStart    = NULL;
    cudaEvent_t evAssigned = NULL;
    cudaEvent_t evDone     = NULL;

    float totalAssignMs = 0.0f;
    float totalThrustMs = 0.0f;
    float assignMs = 0.0f, thrustMs = 0.0f;

    int    ok        = 0;
    int    iteration = 0;
    int    changed   = 0;
    Timer  timer;

    initCentroids(data, centroids);

    // Thrust zglasza bledy wyjatkami (np. thrust::system_error), a nie kodem
    // powrotu, dlatego cala praca na GPU jest w try. Bledy funkcji CUDA
    // obslugujemy jak w gpu1: cudaCheck + goto cleanup.
    try {
        printf("Inicjalizacja CUDA\n");
        timer.start();
        if (!cudaCheck(cudaFree(0), "inicjalizacja CUDA")) goto cleanup;
        printf("Czas inicjalizacji CUDA: %.1f ms\n", timer.stopMs());

        if (!cudaCheck(cudaEventCreate(&evStart), "cudaEventCreate")) goto cleanup;
        if (!cudaCheck(cudaEventCreate(&evAssigned), "cudaEventCreate")) goto cleanup;
        if (!cudaCheck(cudaEventCreate(&evDone), "cudaEventCreate")) goto cleanup;

        printf("Kopiowanie danych CPU -> GPU\n");
        timer.start();

        if (!cudaCheck(cudaMalloc(&d_points, pointsBytes), "cudaMalloc d_points")) goto cleanup;
        if (!cudaCheck(cudaMalloc(&d_centroids, centroidsBytes), "cudaMalloc d_centroids")) goto cleanup;
        if (!cudaCheck(cudaMalloc(&d_labels, labelsBytes), "cudaMalloc d_labels")) goto cleanup;
        if (!cudaCheck(cudaMalloc(&d_changed, sizeof(int)), "cudaMalloc d_changed")) goto cleanup;

        if (!cudaCheck(cudaMemcpy(d_points, data->points, pointsBytes, cudaMemcpyHostToDevice), "cudaMemcpy d_points")) goto cleanup;
        if (!cudaCheck(cudaMemcpy(d_centroids, centroids, centroidsBytes, cudaMemcpyHostToDevice), "cudaMemcpy d_centroids")) goto cleanup;
        if (!cudaCheck(cudaMemset(d_labels, 0xFF, labelsBytes), "cudaMemset d_labels")) goto cleanup;

        // Bufory Thrusta: alokacja raz, przed petla.
        keys.resize(N);
        idx.resize(N);
        clusterIds.resize(k);
        clusterCounts.resize(k);
        clusterSums.resize((size_t)k * d);

        printf("Czas kopiowania CPU -> GPU: %.1f ms\n", timer.stopMs());

        // Opakowania surowych wskaznikow z cudaMalloc, zeby Thrust wiedzial,
        // ze to pamiec karty.
        thrust::device_ptr<const double> points(d_points);
        thrust::device_ptr<int>          labelsPtr(d_labels);

        while (iteration < MAX_ITERATIONS) {
            iteration++;

            if (!cudaCheck(cudaMemset(d_changed, 0, sizeof(int)), "cudaMemset d_changed")) goto cleanup;
            if (!cudaCheck(cudaEventRecord(evStart), "cudaEventRecord")) goto cleanup;

            // ---- 1. Przypisanie (wlasny kernel) ----
            assignLabelsKernel<<<blocks, BLOCK_SIZE, centroidsBytes>>>(d_points, d_centroids, d_labels,
                                                                       d_changed, N, d, k);
            if (!cudaCheck(cudaGetLastError(), "uruchomienie assignLabelsKernel")) goto cleanup;
            if (!cudaCheck(cudaEventRecord(evAssigned), "cudaEventRecord")) goto cleanup;

            // ---- 2. Sortowanie numerow punktow po numerze klastra ----
            // keys = kopia etykiet (sort ja przestawi), idx = 0, 1, ..., N-1.
            // Po sort_by_key: keys = 0 0 0 1 1 2 ..., idx = numery punktow w tej kolejnosci.
            thrust::copy(labelsPtr, labelsPtr + N, keys.begin());
            thrust::sequence(idx.begin(), idx.end());
            thrust::sort_by_key(keys.begin(), keys.end(), idx.begin());

            // ---- 3. Licznosci: suma jedynek dla kazdej grupy rownych kluczy ----
            // reduce_by_key zwraca koniec zapisanych kluczy; m = liczba niepustych klastrow.
            auto ends = thrust::reduce_by_key(keys.begin(), keys.end(),
                                              thrust::make_constant_iterator(1),
                                              clusterIds.begin(), clusterCounts.begin());
            int m = (int)(ends.first - clusterIds.begin());

            // ---- 4. Sumy: osobno dla kazdej wspolrzednej j ----
            // permutation_iterator czyta points[j * N + idx[p]], czyli wspolrzedna j
            // punktu stojacego na pozycji p po sortowaniu - bez kopiowania punktow.
            // Klucze wyniku sa takie same jak w kroku 3, wiec je pomijamy (discard_iterator).
            for (int j = 0; j < d; j++) {
                auto coords = thrust::make_permutation_iterator(points + (size_t)j * N, idx.begin());
                thrust::reduce_by_key(keys.begin(), keys.end(), coords,
                                      thrust::make_discard_iterator(),
                                      clusterSums.begin() + (size_t)j * k);
            }

            // ---- 5. Nowe centroidy = suma / licznosc, zapis po numerze klastra ----
            updateCentroidsKernel<<<1, k * d>>>(thrust::raw_pointer_cast(clusterIds.data()),
                                                thrust::raw_pointer_cast(clusterCounts.data()),
                                                thrust::raw_pointer_cast(clusterSums.data()),
                                                m, d_centroids, d, k);
            if (!cudaCheck(cudaGetLastError(), "uruchomienie updateCentroidsKernel")) goto cleanup;
            if (!cudaCheck(cudaEventRecord(evDone), "cudaEventRecord")) goto cleanup;

            if (!cudaCheck(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy changed")) goto cleanup;

            if (!cudaCheck(cudaEventSynchronize(evDone), "cudaEventSynchronize")) goto cleanup;
            if (!cudaCheck(cudaEventElapsedTime(&assignMs, evStart, evAssigned), "cudaEventElapsedTime")) goto cleanup;
            if (!cudaCheck(cudaEventElapsedTime(&thrustMs, evAssigned, evDone), "cudaEventElapsedTime")) goto cleanup;

            totalAssignMs += assignMs;
            totalThrustMs += thrustMs;

            printf("Iteracja %3d: zmienilo klaster %d punktow (kernele: %.2f ms)\n",
                   iteration, changed, assignMs + thrustMs);

            if (changed == 0) {
                break;
            }
        }

        printf("Czas (suma ze wszystkich iteracji):\n");
        printf("    przypisanie (assignLabelsKernel):            %10.1f ms\n", totalAssignMs);
        printf("    nowe centroidy (Thrust + updateCentroids):   %10.1f ms\n", totalThrustMs);

        printf("Kopiowanie wynikow GPU -> CPU\n");
        timer.start();

        if (!cudaCheck(cudaMemcpy(labels, d_labels, labelsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy labels")) goto cleanup;
        if (!cudaCheck(cudaMemcpy(centroids, d_centroids, centroidsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy centroids")) goto cleanup;

        printf("Czas kopiowania GPU -> CPU: %.1f ms\n", timer.stopMs());

        ok = 1;
    } catch (const std::exception& e) {
        printf("Blad Thrust/CUDA: %s\n", e.what());
        ok = 0;
    }

cleanup:
    if (evStart)    cudaEventDestroy(evStart);
    if (evAssigned) cudaEventDestroy(evAssigned);
    if (evDone)     cudaEventDestroy(evDone);

    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_labels);
    cudaFree(d_changed);
    // Bufory Thrusta (device_vector) zwalniaja sie same przy wyjsciu z funkcji.

    *iterations = iteration;
    return ok;
}