#include <float.h>
#include <stdio.h>

#include <cuda_runtime.h>

#include "kmeans_gpu1.h"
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
// Kernel 1: przypisanie punktow i sumowanie ich w klastrach.
// Jeden watek = jeden punkt (watek i liczy punkt i).
//
// Pamiec wspoldzielona bloku (rozmiar podany przy uruchomieniu):
//   sCentroids  k * d double  - kopia centroidow (czytana k * d razy przez kazdy watek)
//   sSums       k * d double  - sumy wspolrzednych punktow TEGO bloku, uklad [j * k + c]
//   sCounts     k     int     - ile punktow TEGO bloku trafilo do kazdego klastra
//   sChanged    1     int     - ile punktow TEGO bloku zmienilo klaster
//
// Watki dodaja swoje punkty do sum bloku (atomicAdd w pamieci wspoldzielonej),
// a na koniec blok dodaje swoje sumy i licznik zmian do globalnych (atomicAdd
// w pamieci globalnej, jeden na kazda liczbe, a nie jeden na kazdy punkt).
// ---------------------------------------------------------------------------
__global__ void assignAccumulateKernel(const double* points, const double* centroids,
                                       int* labels, double* sums, int* counts,
                                       int* changed, int N, int d, int k)
{
    // Jeden obszar pamieci wspoldzielonej dzielimy na cztery tablice.
    // Najpierw double, potem int, zeby kazda tablica byla dobrze wyrownana.
    extern __shared__ double shared[];
    double* sCentroids = shared;
    double* sSums      = shared + k * d;
    int*    sCounts    = (int*)(shared + 2 * k * d);
    int*    sChanged   = sCounts + k;

    // 1. Blok kopiuje centroidy i zeruje swoje sumy, licznosci i licznik zmian.
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        sCentroids[t] = centroids[t];
        sSums[t]      = 0.0;
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        sCounts[t] = 0;
    }
    if (threadIdx.x == 0) {
        *sChanged = 0;
    }
    __syncthreads();

    // 2. Kazdy watek z punktem: przypisanie i dodanie punktu do sum bloku.
    //    Nie robimy "return" dla i >= N, bo ponizej jest jeszcze jedno
    //    __syncthreads, do ktorego musza dojsc wszystkie watki bloku.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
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

        // Zmiane liczymy w liczniku bloku (pamiec wspoldzielona),
        // a nie od razu w globalnym.
        if (labels[i] != best) {
            labels[i] = best;
            atomicAdd(sChanged, 1);
        }

        // Wiele watkow bloku dodaje naraz do sum tego samego klastra,
        // wiec atomicAdd - ale w szybkiej pamieci wspoldzielonej.
        atomicAdd(&sCounts[best], 1);
        for (int j = 0; j < d; j++) {
            atomicAdd(&sSums[j * k + best], points[(size_t)j * N + i]);
        }
    }

    // 3. Czekamy, az wszystkie watki bloku dodadza swoje punkty.
    __syncthreads();

    // 4. Blok dodaje swoje sumy, licznosci i licznik zmian do globalnych.
    //    Robia to wszystkie bloki naraz, wiec znowu atomicAdd.
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        atomicAdd(&sums[t], sSums[t]);
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        atomicAdd(&counts[t], sCounts[t]);
    }
    if (threadIdx.x == 0 && *sChanged > 0) {
        atomicAdd(changed, *sChanged);   // jeden atomik na blok zamiast na kazdy zmieniony punkt
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: nowe centroidy = suma / licznosc.
// Jeden watek = jedna liczba centroidu (k * d watkow, najwyzej 400).
// Watek t liczy centroids[t], gdzie t = j * k + c, wiec klaster to c = t % k.
// ---------------------------------------------------------------------------
__global__ void finalizeKernel(const double* sums, const int* counts,
                               double* centroids, int d, int k)
{
    int t = threadIdx.x;
    if (t >= k * d) {
        return;
    }

    int c = t % k;
    if (counts[c] > 0) {
        centroids[t] = sums[t] / counts[c];
    }
}

int kmeansGpu1(const Dataset* data, double* centroids, int* labels, int* iterations)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    const size_t pointsBytes    = (size_t)N * d * sizeof(double);
    const size_t centroidsBytes = (size_t)k * d * sizeof(double);
    const size_t labelsBytes    = (size_t)N * sizeof(int);

    const int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Pamiec wspoldzielona kernela 1: centroidy i sumy (2 * k * d double)
    // + licznosci (k int) + licznik zmian bloku (1 int).
    const size_t sharedBytes = 2 * centroidsBytes + (k + 1) * sizeof(int);

    double* d_points    = NULL;     // przedrostek d_ = pamiec na GPU (device)
    double* d_centroids = NULL;
    int*    d_labels    = NULL;
    double* d_sums      = NULL;     // k * d sum wspolrzednych
    int*    d_counts    = NULL;     // k licznosci klastrow
    int*    d_changed   = NULL;     // licznik punktow, ktore zmienily klaster

    // Eventy CUDA: "znaczniki czasu" wstawiane miedzy kernele na karcie.
    cudaEvent_t evStart    = NULL;
    cudaEvent_t evAssigned = NULL;
    cudaEvent_t evDone     = NULL;

    // Laczny czas kazdego kernela ze wszystkich iteracji (ms).
    float totalAssignMs   = 0.0f;
    float totalFinalizeMs = 0.0f;
    float assignMs = 0.0f, finalizeMs = 0.0f;

    int    ok        = 0;
    int    iteration = 0;
    int    changed   = 0;
    Timer  timer;

    initCentroids(data, centroids);

    // Pierwsze wywolanie CUDA uruchamia karte (tworzy kontekst), co trwa kilkaset ms.
    // Robimy to osobno, zeby ten czas nie zawyzal pomiaru kopiowania.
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
    if (!cudaCheck(cudaMalloc(&d_sums, centroidsBytes), "cudaMalloc d_sums")) goto cleanup;
    if (!cudaCheck(cudaMalloc(&d_counts, k * sizeof(int)), "cudaMalloc d_counts")) goto cleanup;
    if (!cudaCheck(cudaMalloc(&d_changed, sizeof(int)), "cudaMalloc d_changed")) goto cleanup;

    if (!cudaCheck(cudaMemcpy(d_points, data->points, pointsBytes, cudaMemcpyHostToDevice), "cudaMemcpy d_points")) goto cleanup;
    if (!cudaCheck(cudaMemcpy(d_centroids, centroids, centroidsBytes, cudaMemcpyHostToDevice), "cudaMemcpy d_centroids")) goto cleanup;

    if (!cudaCheck(cudaMemset(d_labels, 0xFF, labelsBytes), "cudaMemset d_labels")) goto cleanup;

    printf("Czas kopiowania CPU -> GPU: %.1f ms\n", timer.stopMs());

    while (iteration < MAX_ITERATIONS) {
        iteration++;

        if (!cudaCheck(cudaMemset(d_changed, 0, sizeof(int)), "cudaMemset d_changed")) goto cleanup;
        if (!cudaCheck(cudaMemset(d_sums, 0, centroidsBytes), "cudaMemset d_sums")) goto cleanup;
        if (!cudaCheck(cudaMemset(d_counts, 0, k * sizeof(int)), "cudaMemset d_counts")) goto cleanup;

        // Znacznik przed kazdym kernelem i po ostatnim: karta zapisuje w nim
        // moment, w ktorym do niego doszla.
        if (!cudaCheck(cudaEventRecord(evStart), "cudaEventRecord")) goto cleanup;

        assignAccumulateKernel<<<blocks, BLOCK_SIZE, sharedBytes>>>(d_points, d_centroids, d_labels,
                                                                     d_sums, d_counts, d_changed, N, d, k);
        if (!cudaCheck(cudaGetLastError(), "uruchomienie assignAccumulateKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evAssigned), "cudaEventRecord")) goto cleanup;

        finalizeKernel<<<1, k * d>>>(d_sums, d_counts, d_centroids, d, k);
        if (!cudaCheck(cudaGetLastError(), "uruchomienie finalizeKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evDone), "cudaEventRecord")) goto cleanup;

        if (!cudaCheck(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy changed")) goto cleanup;

        // Kernele dzialaja asynchronicznie, wiec czekamy na ostatni znacznik,
        // a potem odczytujemy czasy miedzy znacznikami (w ms).
        if (!cudaCheck(cudaEventSynchronize(evDone), "cudaEventSynchronize")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&assignMs, evStart, evAssigned), "cudaEventElapsedTime")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&finalizeMs, evAssigned, evDone), "cudaEventElapsedTime")) goto cleanup;

        totalAssignMs   += assignMs;
        totalFinalizeMs += finalizeMs;

        printf("Iteracja %3d: zmienilo klaster %d punktow (kernele: %.2f ms)\n",
               iteration, changed, assignMs + finalizeMs);

        if (changed == 0) {
            break;
        }
    }

    printf("Czas kerneli (suma ze wszystkich iteracji):\n");
    printf("    przypisanie + sumowanie (assignAccumulateKernel): %10.1f ms\n", totalAssignMs);
    printf("    nowe centroidy (finalizeKernel):                  %10.1f ms\n", totalFinalizeMs);

    printf("Kopiowanie wynikow GPU -> CPU\n");
    timer.start();

    if (!cudaCheck(cudaMemcpy(labels, d_labels, labelsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy labels")) goto cleanup;
    if (!cudaCheck(cudaMemcpy(centroids, d_centroids, centroidsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy centroids")) goto cleanup;

    printf("Czas kopiowania GPU -> CPU: %.1f ms\n", timer.stopMs());

    ok = 1;

cleanup:
    if (evStart)    cudaEventDestroy(evStart);
    if (evAssigned) cudaEventDestroy(evAssigned);
    if (evDone)     cudaEventDestroy(evDone);

    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_labels);
    cudaFree(d_sums);
    cudaFree(d_counts);
    cudaFree(d_changed);

    *iterations = iteration;
    return ok;
}