#include <stdio.h>
#include <stdlib.h>

#include "io.h"

static int checkHeader(int N, int d, int k)
{
    if (N < 1) { printf("Blad: liczba punktow N = %d musi byc >= 1.\n", N); return 0; }
    if (d < 1 || d > MAX_DIM) { printf("Blad: liczba wymiarow d = %d spoza zakresu 1-%d.\n", d, MAX_DIM); return 0; }
    if (k < 2 || k > MAX_K) { printf("Blad: liczba klastrow k = %d spoza zakresu 2-%d.\n", k, MAX_K); return 0; }
    if (k > N) { printf("Blad: klastrow (k = %d) jest wiecej niz punktow (N = %d).\n", k, N); return 0; }
    return 1;
}

// W pliku punkty leza po kolei (AoS): x0 y0 z0, x1 y1 z1, ...
// Kazda wspolrzedna od razu zapisujemy w ukladzie SoA: points[j * N + i],
// czyli najpierw wspolrzedna 0 wszystkich punktow, potem wspolrzedna 1 itd.
// Dzieki temu na GPU sasiednie watki (sasiednie i) czytaja sasiednie adresy
// i odczyt warpu jest laczony.
int readTxt(const char* path, Dataset* data)
{
    data->points = NULL;

    FILE* file = fopen(path, "r");
    if (file == NULL) {
        printf("Blad: nie mozna otworzyc pliku \"%s\".\n", path);
        return 0;
    }

    if (fscanf(file, "%d %d %d", &data->N, &data->d, &data->k) != 3) {
        printf("Blad: pierwsza linia pliku musi zawierac trzy liczby: N d k.\n");
        fclose(file);
        return 0;
    }

    if (!checkHeader(data->N, data->d, data->k)) {
        fclose(file);
        return 0;
    }

    const int N = data->N;
    const int d = data->d;

    size_t bytes = (size_t)N * d * sizeof(double);
    data->points = (double*)malloc(bytes);
    if (data->points == NULL) {
        printf("Blad: brak pamieci na %zu bajtow danych.\n", bytes);
        fclose(file);
        return 0;
    }

    int step = N / 10;
    if (step == 0) step = 1;

    // ukladanie punktow w ukladzie SoA
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < d; j++) {
            if (fscanf(file, "%lf", &data->points[(size_t)j * N + i]) != 1) {
                printf("\nBlad: nie udalo sie wczytac wspolrzednej %d punktu %d.\n", j, i);
                freeDataset(data);
                fclose(file);
                return 0;
            }
        }

        // wypisywanie postepu wczytywania
        if ((i + 1) % step == 0 || i + 1 == N) {
            printf("\rWczytywanie: %3d%%", (int)((i + 1) * 100LL / N));
            fflush(stdout);
        }
    }
    printf("\n");

    fclose(file);
    return 1;
}

#define BIN_CHUNK 100000

int readBin(const char* path, Dataset* data)
{
    data->points = NULL;

    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        printf("Blad: nie mozna otworzyc pliku \"%s\".\n", path);
        return 0;
    }

    int header[3];
    if (fread(header, sizeof(int), 3, file) != 3) {
        printf("Blad: plik jest za krotki, brak naglowka N d k.\n");
        fclose(file);
        return 0;
    }
    data->N = header[0];
    data->d = header[1];
    data->k = header[2];

    if (!checkHeader(data->N, data->d, data->k)) {
        fclose(file);
        return 0;
    }

    const int N = data->N;
    const int d = data->d;

    size_t bytes = (size_t)N * d * sizeof(double);
    data->points = (double*)malloc(bytes);

    double* buffer = (double*)malloc((size_t)BIN_CHUNK * d * sizeof(double));

    if (data->points == NULL || buffer == NULL) {
        printf("Blad: brak pamieci na dane.\n");
        free(buffer);
        freeDataset(data);
        fclose(file);
        return 0;
    }

    // Bufor ma porcje punktow w kolejnosci z pliku (AoS): buffer[p * d + j].
    // Przepisujemy je do ukladu SoA: points[j * N + i].
    // czyli najpierw wspolrzedna 0 wszystkich punktow, potem wspolrzedna 1 itd.
    // Dzieki temu na GPU sasiednie watki (sasiednie i) czytaja sasiednie adresy
    // i odczyt warpu jest laczony.
    for (int first = 0; first < N; first += BIN_CHUNK) {
        int count = N - first;
        if (count > BIN_CHUNK) count = BIN_CHUNK;

        size_t expected = (size_t)count * d;
        if (fread(buffer, sizeof(double), expected, file) != expected) {
            printf("\nBlad: plik jest za krotki (brakuje danych od punktu %d).\n", first);
            free(buffer);
            freeDataset(data);
            fclose(file);
            return 0;
        }
        for (int p = 0; p < count; p++) {
            int i = first + p;
            for (int j = 0; j < d; j++) {
                data->points[(size_t)j * N + i] = buffer[(size_t)p * d + j];
            }
        }

        printf("\rWczytywanie: %3d%%", (int)((first + count) * 100LL / N));
        fflush(stdout);
    }
    printf("\n");

    free(buffer);
    fclose(file);
    return 1;
}

int writeResult(const char* path, const Dataset* data, const double* centroids, const int* labels)
{
    const int N = data->N;
    const int d = data->d;
    const int k = data->k;

    FILE* file = fopen(path, "w");
    if (file == NULL) {
        printf("Blad: nie mozna utworzyc pliku \"%s\".\n", path);
        return 0;
    }

    for (int c = 0; c < k; c++) {
        for (int j = 0; j < d; j++) {
            fprintf(file, "%10.4f", centroids[j * k + c]);
        }
        fprintf(file, "\r\n");
    }

    int step = N / 10;
    if (step == 0) step = 1;

    for (int i = 0; i < N; i++) {
        fprintf(file, "%3d\r\n", labels[i]);

        if ((i + 1) % step == 0 || i + 1 == N) {
            printf("\rZapis: %3d%%", (int)((i + 1) * 100LL / N));
            fflush(stdout);
        }
    }
    printf("\n");

    if (fclose(file) != 0) {
        printf("Blad: nie udalo sie zapisac pliku \"%s\".\n", path);
        return 0;
    }
    return 1;
}

void freeDataset(Dataset* data)
{
    free(data->points);
    data->points = NULL;
}