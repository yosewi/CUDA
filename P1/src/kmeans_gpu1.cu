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
// Kernel 1: przypisanie punktow do najblizszego centroidu.
// Jeden watek = jeden punkt (watek i liczy punkt i).
// Centroidy sa najpierw kopiowane do pamieci wspoldzielonej bloku,
// bo kazdy watek czyta je k * d razy.
// ---------------------------------------------------------------------------
__global__ void assignKernel(const double* points, const double* centroids,
                             int* labels, int* changed, int N, int d, int k)
{
    // Pamiec wspoldzielona o rozmiarze podanym przy uruchomieniu kernela
    // (trzeci parametr w <<<...>>>): tu k * d liczb double.
    extern __shared__ double sCentroids[];

    // 1. Caly blok wspolnie kopiuje centroidy z pamieci globalnej.
    //    Liczb jest k * d (do 400), a watkow 256, wiec kazdy watek
    //    kopiuje co blockDim.x-ta liczbe, az skopiuja wszystkie.
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        sCentroids[t] = centroids[t];
    }

    // 2. Czekamy, az kopia bedzie kompletna. __syncthreads musza wywolac
    //    wszystkie watki bloku, dlatego sprawdzenie i >= N jest dopiero ponizej.
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    // 3. Szukanie najblizszego centroidu, jak wczesniej, ale centroidy
    //    czytamy z szybkiej pamieci wspoldzielonej.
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
        atomicAdd(changed, 1);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: sumowanie punktow w klastrach.
// Jeden watek = jeden punkt: dodaje swoje wspolrzedne do sumy swojego klastra.
// Wiele watkow dodaje do tych samych komorek, wiec atomicAdd.
// ---------------------------------------------------------------------------
__global__ void accumulateKernel(const double* points, const int* labels,
                                 double* sums, int* counts, int N, int d, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    int c = labels[i];
    atomicAdd(&counts[c], 1);
    for (int j = 0; j < d; j++) {
        atomicAdd(&sums[j * k + c], points[(size_t)j * N + i]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: nowe centroidy = suma / licznosc.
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

    double* d_points    = NULL;     // przedrostek d_ = pamiec na GPU (device)
    double* d_centroids = NULL;
    int*    d_labels    = NULL;
    double* d_sums      = NULL;     // k * d sum wspolrzednych
    int*    d_counts    = NULL;     // k licznosci klastrow
    int*    d_changed   = NULL;     // licznik punktow, ktore zmienily klaster

    // Eventy CUDA: "znaczniki czasu" wstawiane miedzy kernele na karcie.
    cudaEvent_t evStart    = NULL;
    cudaEvent_t evAssigned = NULL;
    cudaEvent_t evSummed   = NULL;
    cudaEvent_t evDone     = NULL;

    // Laczny czas kazdego kernela ze wszystkich iteracji (ms).
    float totalAssignMs   = 0.0f;
    float totalSumMs      = 0.0f;
    float totalFinalizeMs = 0.0f;
    float assignMs = 0.0f, sumMs = 0.0f, finalizeMs = 0.0f;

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
    if (!cudaCheck(cudaEventCreate(&evSummed), "cudaEventCreate")) goto cleanup;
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

        assignKernel<<<blocks, BLOCK_SIZE, centroidsBytes>>>(d_points, d_centroids, d_labels, d_changed, N, d, k);        if (!cudaCheck(cudaGetLastError(), "uruchomienie assignKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evAssigned), "cudaEventRecord")) goto cleanup;

        accumulateKernel<<<blocks, BLOCK_SIZE>>>(d_points, d_labels, d_sums, d_counts, N, d, k);
        if (!cudaCheck(cudaGetLastError(), "uruchomienie accumulateKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evSummed), "cudaEventRecord")) goto cleanup;

        finalizeKernel<<<1, k * d>>>(d_sums, d_counts, d_centroids, d, k);
        if (!cudaCheck(cudaGetLastError(), "uruchomienie finalizeKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evDone), "cudaEventRecord")) goto cleanup;

        if (!cudaCheck(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy changed")) goto cleanup;

        // Kernele dzialaja asynchronicznie, wiec czekamy na ostatni znacznik,
        // a potem odczytujemy czasy miedzy znacznikami (w ms).
        if (!cudaCheck(cudaEventSynchronize(evDone), "cudaEventSynchronize")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&assignMs, evStart, evAssigned), "cudaEventElapsedTime")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&sumMs, evAssigned, evSummed), "cudaEventElapsedTime")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&finalizeMs, evSummed, evDone), "cudaEventElapsedTime")) goto cleanup;

        totalAssignMs   += assignMs;
        totalSumMs      += sumMs;
        totalFinalizeMs += finalizeMs;

        printf("Iteracja %3d: zmienilo klaster %d punktow (kernele: %.2f ms)\n",
               iteration, changed, assignMs + sumMs + finalizeMs);

        if (changed == 0) {
            break;
        }
    }

    printf("Czas kerneli (suma ze wszystkich iteracji):\n");
    printf("    przypisanie (assignKernel):       %10.1f ms\n", totalAssignMs);
    printf("    sumowanie (accumulateKernel):     %10.1f ms\n", totalSumMs);
    printf("    nowe centroidy (finalizeKernel):  %10.1f ms\n", totalFinalizeMs);

    printf("Kopiowanie wynikow GPU -> CPU\n");
    timer.start();

    if (!cudaCheck(cudaMemcpy(labels, d_labels, labelsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy labels")) goto cleanup;
    if (!cudaCheck(cudaMemcpy(centroids, d_centroids, centroidsBytes, cudaMemcpyDeviceToHost), "cudaMemcpy centroids")) goto cleanup;

    printf("Czas kopiowania GPU -> CPU: %.1f ms\n", timer.stopMs());

    ok = 1;

cleanup:
    if (evStart)    cudaEventDestroy(evStart);
    if (evAssigned) cudaEventDestroy(evAssigned);
    if (evSummed)   cudaEventDestroy(evSummed);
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