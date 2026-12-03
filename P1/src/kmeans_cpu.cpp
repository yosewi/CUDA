#include <float.h>
#include <stddef.h>
#include <stdio.h>

#include "kmeans_cpu.h"

// Ustawia centroidy startowe: pierwsze k punktow z danych
void initCentroids(const Dataset* data, double* centroids)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    for (int c = 0; c < k; c++) {
        for (int j = 0; j < d; j++) {
            centroids[j * k + c] = data->points[(size_t)j * N + c];
        }
    }
}

// Przypisuje kazdy punkt do najblizszego centroidu (zapisuje numer w labels).
// Zwraca liczbe punktow, ktore zmienily klaster.
int assignPoints(const Dataset* data, const double* centroids, int* labels)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    int changed = 0;

    for (int i = 0; i < N; i++) {
        // Szukamy centroidu o najmniejszej odleglosci od punktu i.
        int best = 0;
        double bestDist = DBL_MAX;

        for (int c = 0; c < k; c++) {
            // Kwadrat odleglosci
            double dist = 0.0;
            for (int j = 0; j < d; j++) {
                double diff = data->points[(size_t)j * N + i] - centroids[j * k + c];
                dist += diff * diff;
            }

            // przy remisie wygrywa centroid o mniejszym numerze.
            if (dist < bestDist) {
                bestDist = dist;
                best = c;
            }
        }

        // Zapisuje znaleziony najblizszy centroid i odnotowuje ze punkt zmienil klaster
        if (labels[i] != best) {
            labels[i] = best;
            changed++;
        }
    }

    return changed;
}

// Liczy nowe centroidy: srednia punktow kazdego klastra.
// Pusty klaster zachowuje stary centroid.
void updateCentroids(const Dataset* data, const int* labels, double* centroids)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    double sums[MAX_DIM * MAX_K] = {0.0};
    int counts[MAX_K] = {0};

    // Kazdy punkt dodaje swoje wspolrzedne do sumy swojego klastra.
    for (int i = 0; i < N; i++) {
        int c = labels[i];
        counts[c]++;
        for (int j = 0; j < d; j++) {
            sums[j * k + c] += data->points[(size_t)j * N + i];
        }
    }

    // Nowy centroid = suma / licznosc. Pusty klaster zostaje bez zmian
    for (int c = 0; c < k; c++) {
        if (counts[c] == 0) {
            continue;
        }
        for (int j = 0; j < d; j++) {
            centroids[j * k + c] = sums[j * k + c] / counts[c];
        }
    }
}

// Caly algorytm k-means na CPU: centroidy startowe, potem iteracje
// (przypisanie + aktualizacja) az do braku zmian albo MAX_ITERATIONS.
// labels musi miec miejsce na N liczb, centroids na k * d liczb.
// Zwraca liczbe wykonanych iteracji.
int kmeansCpu(const Dataset* data, double* centroids, int* labels)
{
    // -1 = punkt jeszcze nie nalezy do zadnego klastra,
    // wiec w pierwszej iteracji wszystkie punkty licza sie jako zmienione.
    for (int i = 0; i < data->N; i++) {
        labels[i] = 0;
    }

    initCentroids(data, centroids);

    int iteration = 0;
    while (iteration < MAX_ITERATIONS) {
        iteration++;

        int changed = assignPoints(data, centroids, labels);
        updateCentroids(data, labels, centroids);

        printf("Iteracja %3d: zmienilo klaster %d punktow\n", iteration - 1, changed);

        if (changed == 0) {
            break;
        }
    }

    return iteration;
}