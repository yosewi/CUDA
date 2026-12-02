#include <float.h>
#include <stdio.h>

#include <cuda_runtime.h>

#include "kmeans_gpu1.h"
#include "kmeans_cpu.h" 
#include "timer.h"

#define BLOCK_SIZE 256

// Maska wszystkich 32 watkow warpu: w funkcjach *_sync bierze udzial caly warp
// (do tych wywolan zawsze dochodza wszystkie 32 watki).
#define FULL_MASK 0xffffffffu

// Redukcja drzewiasta, tylko osobno dla każdej grupy: w każdym kroku każdy członek grupy
// dodaje wartość najbliższego członka powyżej siebie, a połowa członków odpada
__device__ double sumPeers(unsigned peers, double x)
{
    int lane = threadIdx.x & 31; // numer watku w warpie
    int relPos = __popc(peers & ((1u << lane) - 1)); // pozycja w grupie watkow o tym samym klastrze
    unsigned rest = peers & (0xfffffffeu << lane); // watki w grupie powyzej lane

    // dopoki ktokolwiek w warpie ma jeszcze kogos do dodania
    while (__any_sync(FULL_MASK, rest)) {
        int next = __ffs(rest); // najblizszy watek z grupy po lane
        double t = __shfl_sync(FULL_MASK, x, next - 1); // watek bierze wartosc x watku z numerem o 1 wyzszym
        if (next) {
            x += t; // i dodaje do swojego x
        }
        rest &= __ballot_sync(FULL_MASK, !(relPos & 1)); // z rest zostawiamy tylko te ktore sa na parzystych pozycjach
        relPos >>= 1; // aktualizujemy pozycje zeby byly od 0
    }
    return x;
}

static int cudaCheck(cudaError_t err, const char* what)
{
    if (err != cudaSuccess) {
        printf("Blad CUDA przy \"%s\": %s\n", what, cudaGetErrorString(err));
        return 0;
    }
    return 1;
}


// Kernel 1: przypisanie punktow do najblizszych centroidow i sumowanie ich w bloku.
// Jeden watek = jeden punkt.
// D (liczba wymiarow) jest parametrem szablonu.
// Dzieki temu wspolrzedne punktu leza w rejestrach (tablica x[D])
template <int D>
__global__ void assignAccumulateKernel(const double* points, const double* centroids,
                                       int* labels, double* sums, int* counts,
                                       int* changed, int N, int k)
{
    // Jeden obszar pamieci wspoldzielonej dzielimy na trzy tablice.
    extern __shared__ double shared[];
    double* sCentroids = shared;
    double* sSums = shared + k * D;
    int* sCounts = (int*)(shared + 2 * k * D);

    // Blok kopiuje centroidy i zeruje swoje sumy i licznosci.
    for (int t = threadIdx.x; t < k * D; t += blockDim.x) {
        sCentroids[t] = centroids[t];
        sSums[t] = 0.0;
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        sCounts[t] = 0;
    }
    __syncthreads();

    // Kazdy watek z punktem: przypisanie i dodanie punktu do sum bloku.
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Wspolrzedne punktu czytamy raz do tablicy x (kompilator trzyma ja w rejestrach,
    // bo zna jej rozmiar D). Watek bez punktu ma zera.
    double x[D];
    #pragma unroll
    for (int j = 0; j < D; j++) {
        x[j] = (i < N) ? points[(size_t)j * N + i] : 0.0;
    }

    int best = -1;
    int myChange = 0;

    if (i < N) {
        best = 0;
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

    // agregacja w warpie: jeden atomik na grupe watkow z tym samym klastrem
    unsigned peers = __match_any_sync(FULL_MASK, best);
    int lane = threadIdx.x & 31;
    bool leader = (lane == __ffs(peers) - 1); // najnizszy watek grupy

    if (leader && best >= 0) {
        atomicAdd(&sCounts[best], __popc(peers));
    }
    #pragma unroll
    for (int j = 0; j < D; j++) {
        double sum = sumPeers(peers, x[j]);
        if (leader && best >= 0) {
            atomicAdd(&sSums[j * k + best], sum);
        }
    }

    // Bariera, ktora dodatkowo zwraca, u ilu watkow bloku myChange != 0
    int blockChanges = __syncthreads_count(myChange);

    // Blok dodaje swoje sumy, licznosci i licznik zmian do globalnych.
    for (int t = threadIdx.x; t < k * D; t += blockDim.x) {
        atomicAdd(&sums[t], sSums[t]);
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        atomicAdd(&counts[t], sCounts[t]);
    }
    if (threadIdx.x == 0 && blockChanges > 0) {
        atomicAdd(changed, blockChanges);
    }
}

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

// Uruchamia wersje kernela dla d wczytanego z pliku.
// Wywolanie zaczyna sie od D = MAX_DIM: jesli d == D, uruchamia assignAccumulateKernel<D>,
// a jesli nie, wywoluje launchAssign<D - 1>. Kompilator rozwija te rekurencje w czasie
// kompilacji i sam tworzy wersje kernela dla D = MAX_DIM, MAX_DIM - 1, ..., 1.
template <int D>
void launchAssign(int d, int blocks, size_t sharedBytes,
                  const double* points, const double* centroids, int* labels,
                  double* sums, int* counts, int* changed, int N, int k)
{
    if (d == D) {
        assignAccumulateKernel<D><<<blocks, BLOCK_SIZE, sharedBytes>>>(points, centroids, labels,
                                                                        sums, counts, changed, N, k);
    } else if constexpr (D > 1) {
        launchAssign<D - 1>(d, blocks, sharedBytes, points, centroids, labels, sums, counts, changed, N, k);
    }
}

int kmeansGpu1(const Dataset* data, double* centroids, int* labels, int* iterations)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    const size_t pointsBytes = (size_t)N * d * sizeof(double);
    const size_t centroidsBytes = (size_t)k * d * sizeof(double);
    const size_t labelsBytes = (size_t)N * sizeof(int);

    const int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    const size_t sharedBytes = 2 * centroidsBytes + k * sizeof(int);

    double* d_points = NULL;
    double* d_centroids = NULL;
    int* d_labels = NULL;
    double* d_sums = NULL; // k * d sum wspolrzednych
    int* d_counts = NULL; // k licznosci klastrow
    int* d_changed = NULL; // licznik punktow, ktore zmienily klaster

    cudaEvent_t evStart = NULL;
    cudaEvent_t evAssigned = NULL;
    cudaEvent_t evDone = NULL;

    float totalAssignMs = 0.0f;
    float totalFinalizeMs = 0.0f;
    float assignMs = 0.0f, finalizeMs = 0.0f;

    int ok = 0;
    int iteration = 0;
    int changed = 0;
    Timer timer;

    initCentroids(data, centroids);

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

        launchAssign<MAX_DIM>(d, blocks, sharedBytes, d_points, d_centroids, d_labels,
                              d_sums, d_counts, d_changed, N, k);

        if (!cudaCheck(cudaGetLastError(), "uruchomienie assignAccumulateKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evAssigned), "cudaEventRecord")) goto cleanup;

        finalizeKernel<<<1, k * d>>>(d_sums, d_counts, d_centroids, d, k);
        if (!cudaCheck(cudaGetLastError(), "uruchomienie finalizeKernel")) goto cleanup;
        if (!cudaCheck(cudaEventRecord(evDone), "cudaEventRecord")) goto cleanup;

        if (!cudaCheck(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy changed")) goto cleanup;

        if (!cudaCheck(cudaEventSynchronize(evDone), "cudaEventSynchronize")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&assignMs, evStart, evAssigned), "cudaEventElapsedTime")) goto cleanup;
        if (!cudaCheck(cudaEventElapsedTime(&finalizeMs, evAssigned, evDone), "cudaEventElapsedTime")) goto cleanup;

        totalAssignMs += assignMs;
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
    if (evStart) cudaEventDestroy(evStart);
    if (evAssigned) cudaEventDestroy(evAssigned);
    if (evDone) cudaEventDestroy(evDone);

    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_labels);
    cudaFree(d_sums);
    cudaFree(d_counts);
    cudaFree(d_changed);

    *iterations = iteration;
    return ok;
}