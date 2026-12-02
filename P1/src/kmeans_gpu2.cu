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
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/functional.h>

#include "kmeans_gpu2.h"
#include "kmeans_cpu.h"
#include "timer.h"

#define BLOCK_SIZE 256

// Ile wspolrzednych sumuje jeden reduce_by_key (rozmiar grupy w krotce).
#define GROUP 4

// Wartosc redukowana w jednym przebiegu: licznosc i sumy GROUP wspolrzednych.
typedef thrust::tuple<int, double, double, double, double> Acc;

// Dodawanie dwoch krotek element po elemencie.
struct AddAcc
{
    __host__ __device__ Acc operator()(const Acc& a, const Acc& b) const
    {
        return Acc(thrust::get<0>(a) + thrust::get<0>(b),
                   thrust::get<1>(a) + thrust::get<1>(b),
                   thrust::get<2>(a) + thrust::get<2>(b),
                   thrust::get<3>(a) + thrust::get<3>(b),
                   thrust::get<4>(a) + thrust::get<4>(b));
    }
};

static int cudaCheck(cudaError_t err, const char* what)
{
    if (err != cudaSuccess) {
        printf("Blad CUDA przy \"%s\": %s\n", what, cudaGetErrorString(err));
        return 0;
    }
    return 1;
}

// kernel jak gpu1 ale bez sumowania czyli tylko przypisanie i liczba zmian
template <int D>
__global__ void assignLabelsKernel(const double* points, const double* centroids,
                                   int* labels, int* changed, int N, int k)
{
    extern __shared__ double sCentroids[];

    for (int t = threadIdx.x; t < k * D; t += blockDim.x) {
        sCentroids[t] = centroids[t];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int myChange = 0; // 1, jesli punkt tego watku zmienil klaster

    if (i < N) {
        // Wspolrzedne punktu czytamy raz do tablicy x (rejestry), jak w gpu1.
        double x[D];
        #pragma unroll
        for (int j = 0; j < D; j++) {
            x[j] = points[(size_t)j * N + i];
        }
        int best = 0;
        double bestDist = DBL_MAX;

        for (int c = 0; c < k; c++) {
            double dist = 0.0;
            #pragma unroll
            for (int j = 0; j < D; j++) {
                double diff = x[j] - sCentroids[j * k + c];
                dist += diff * diff;
            }
            if (dist < bestDist) {
                bestDist = dist;
                best = c;
            }
        }

        if (labels[i] != best) {
            labels[i] = best;
            myChange = 1;
        }
    }

    // Bariera, ktora dodatkowo zwraca, u ilu watkow bloku myChange != 0.
    int blockChanges = __syncthreads_count(myChange);

    if (threadIdx.x == 0 && blockChanges > 0) {
        atomicAdd(changed, blockChanges);
    }
}

__global__ void updateCentroidsKernel(const int* clusterIds, const int* clusterCounts,
                                      const double* clusterSums, int m,
                                      double* centroids, int d, int k)
{
    int t = threadIdx.x;
    if (t >= k * d) {
        return;
    }

    int j = t / k; // wspolrzedna
    int p = t % k; // pozycja w wyniku reduce_by_key
    if (p >= m) {
        return; // takiej pozycji nie ma (sa puste klastry)
    }

    int c = clusterIds[p];
    centroids[j * k + c] = clusterSums[j * k + p] / clusterCounts[p];
}

// Uruchamia wersje assignLabelsKernel dla d z pliku (rekurencja szablonow, jak launchAssign w gpu1).
template <int D>
void launchLabels(int d, int blocks, size_t sharedBytes, const double* points, const double* centroids,
                  int* labels, int* changed, int N, int k)
{
    if (d == D) {
        assignLabelsKernel<D><<<blocks, BLOCK_SIZE, sharedBytes>>>(points, centroids, labels, changed, N, k);
    } else if constexpr (D > 1) {
        launchLabels<D - 1>(d, blocks, sharedBytes, points, centroids, labels, changed, N, k);
    }
}

int kmeansGpu2(const Dataset* data, double* centroids, int* labels, int* iterations)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    const size_t pointsBytes = (size_t)N * d * sizeof(double);
    const size_t centroidsBytes = (size_t)k * d * sizeof(double);
    const size_t labelsBytes = (size_t)N * sizeof(int);

    const int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    double* d_points = NULL;
    double* d_centroids = NULL;
    int* d_labels = NULL;
    int* d_changed = NULL;

    thrust::device_vector<int> keys; // N: kopia etykiet, sortowana
    thrust::device_vector<int> idx;  // N: numery punktow, sortowane razem z keys
    thrust::device_vector<int> clusterIds; // k: numery niepustych klastrow
    thrust::device_vector<int> clusterCounts; // k: ich licznosci
    thrust::device_vector<double> clusterSums; // k * dPad: ich sumy, uklad [j * k + p]

    // Wspolrzedne sumujemy grupami po GROUP, wiec d zaokraglamy w gore do wielokrotnosci GROUP.
    const int groups = (d + GROUP - 1) / GROUP;
    const int dPad = groups * GROUP;

    cudaEvent_t evStart = NULL;
    cudaEvent_t evAssigned = NULL;
    cudaEvent_t evDone  = NULL;

    float totalAssignMs = 0.0f;
    float totalThrustMs = 0.0f;
    float assignMs = 0.0f, thrustMs = 0.0f;

    int ok = 0;
    int iteration = 0;
    int changed = 0;
    Timer timer;

    initCentroids(data, centroids);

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

        keys.resize(N);
        idx.resize(N);
        clusterIds.resize(k);
        clusterCounts.resize(k);
        clusterSums.resize((size_t)k * dPad);

        printf("Czas kopiowania CPU -> GPU: %.1f ms\n", timer.stopMs());

        thrust::device_ptr<const double> points(d_points);
        thrust::device_ptr<int> labelsPtr(d_labels);

        while (iteration < MAX_ITERATIONS) {
            iteration++;

            if (!cudaCheck(cudaMemset(d_changed, 0, sizeof(int)), "cudaMemset d_changed")) goto cleanup;
            if (!cudaCheck(cudaEventRecord(evStart), "cudaEventRecord")) goto cleanup;

            launchLabels<MAX_DIM>(d, blocks, centroidsBytes, d_points, d_centroids, d_labels,
                                  d_changed, N, k);

            if (!cudaCheck(cudaGetLastError(), "uruchomienie assignLabelsKernel")) goto cleanup;
            if (!cudaCheck(cudaEventRecord(evAssigned), "cudaEventRecord")) goto cleanup;

            // Sortowanie numerow punktow po numerze klastra
            // keys = kopia etykiet (sort ja przestawi), idx = 0, 1, ..., N-1.
            // Po sort_by_key: keys = 0 0 0 1 1 2 ..., idx = numery punktow w tej kolejnosci.
            thrust::copy(labelsPtr, labelsPtr + N, keys.begin());
            thrust::sequence(idx.begin(), idx.end()); // wpisuje do idx liczby 0, 1, 2, …, N−1
            thrust::sort_by_key(keys.begin(), keys.end(), idx.begin());

            // Licznosci i sumy wspolrzednych naraz (fusion): jeden reduce_by_key na grupe
            // GROUP wspolrzednych zamiast osobnego przebiegu na licznosci i na kazda wspolrzedna.
            // Wartosci to krotki (1, x_j0, x_j0+1, x_j0+2, x_j0+3) skladane zip_iteratorem,
            // a permutation_iterator czyta points[j * N + idx[p]], czyli wspolrzedna j
            // punktu stojacego na pozycji p po sortowaniu.
            // Wiersze ponad d (dopelnienie grupy) czytaja wiersz d-1, a ich sumy trafiaja
            // do nieuzywanych wierszy clusterSums. Licznosci kazda grupa liczy tak samo.
            int m = 0;
            for (int g = 0; g < groups; g++) {
                const int j0 = g * GROUP;
                auto row = [&](int s) {
                    int j = j0 + s;
                    if (j >= d) j = d - 1;
                    return thrust::make_permutation_iterator(points + (size_t)j * N, idx.begin());
                };

                auto values = thrust::make_zip_iterator(thrust::make_tuple(
                    thrust::make_constant_iterator(1), row(0), row(1), row(2), row(3)));
                auto sums = thrust::make_zip_iterator(thrust::make_tuple(
                    clusterCounts.begin(),
                    clusterSums.begin() + (size_t)(j0 + 0) * k,
                    clusterSums.begin() + (size_t)(j0 + 1) * k,
                    clusterSums.begin() + (size_t)(j0 + 2) * k,
                    clusterSums.begin() + (size_t)(j0 + 3) * k));

                auto ends = thrust::reduce_by_key(keys.begin(), keys.end(), values,
                                                  clusterIds.begin(), sums,
                                                  thrust::equal_to<int>(), AddAcc());
                m = (int)(ends.first - clusterIds.begin()); // liczba niepustych klastrow
            }

            // Nowe centroidy = suma / licznosc, zapis po numerze klastra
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
    if (evStart) cudaEventDestroy(evStart);
    if (evAssigned) cudaEventDestroy(evAssigned);
    if (evDone) cudaEventDestroy(evDone);

    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_labels);
    cudaFree(d_changed);

    *iterations = iteration;
    return ok;
}