#ifndef KMEANS_GPU2_H
#define KMEANS_GPU2_H

#include "common.h"

// K-means na GPU, wersja gpu2: przypisanie wlasnym kernelem,
// nowe centroidy przez Thrust (sort_by_key + reduce_by_key).
// Wynik w tym samym ukladzie co kmeansCpu: centroids (k * d, SoA), labels (N).
// Liczba wykonanych iteracji trafia do *iterations.
// Zwraca 1, gdy sie udalo, 0 przy bledzie (komunikat jest juz wypisany).
int kmeansGpu2(const Dataset* data, double* centroids, int* labels, int* iterations);

#endif