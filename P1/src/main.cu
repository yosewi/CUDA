#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "timer.h"
#include "common.h"
#include "io.h"
#include "kmeans_cpu.h"
#include "kmeans_gpu1.h"
#include "kmeans_gpu2.h"

static void printUsage(const char* programName)
{
    printf("Uzycie:\n");
    printf("    %s data_format computation_method input_file output_file\n\n", programName);
    printf("    data_format:        txt | bin\n");
    printf("    computation_method: gpu1 | gpu2 | cpu\n");
    printf("    input_file:         sciezka do pliku z danymi\n");
    printf("    output_file:        sciezka do pliku z wynikami\n\n");
    printf("Przyklad:\n");
    printf("    %s bin gpu1 dane.bin wynik.txt\n", programName);
}

static int parseFormat(const char* text, DataFormat* format)
{
    if (strcmp(text, "txt") == 0) { *format = FORMAT_TXT; return 1; }
    if (strcmp(text, "bin") == 0) { *format = FORMAT_BIN; return 1; }
    return 0;
}

static int parseMethod(const char* text, Method* method)
{
    if (strcmp(text, "cpu") == 0) { *method = METHOD_CPU;  return 1; }
    if (strcmp(text, "gpu1") == 0) { *method = METHOD_GPU1; return 1; }
    if (strcmp(text, "gpu2") == 0) { *method = METHOD_GPU2; return 1; }
    return 0;
}

static int parseArguments(int argc, char** argv, Options* options)
{
    if (argc != 5) {
        printf("Blad: oczekiwano 4 argumentow, podano %d.\n\n", argc - 1);
        return 0;
    }

    if (!parseFormat(argv[1], &options->format)) {
        printf("Blad: nieznany format danych \"%s\" (dozwolone: txt, bin).\n\n", argv[1]);
        return 0;
    }

    if (!parseMethod(argv[2], &options->method)) {
        printf("Blad: nieznana metoda \"%s\" (dozwolone: gpu1, gpu2, cpu).\n\n", argv[2]);
        return 0;
    }

    options->inputPath  = argv[3];
    options->outputPath = argv[4];
    return 1;
}

static const char* methodTitle(Method method)
{
    switch (method) {
        case METHOD_CPU: return "CPU";
        case METHOD_GPU1: return "GPU (custom kernels)";
        case METHOD_GPU2: return "GPU (Thrust)";
    }
    return "?";
}

int main(int argc, char** argv)
{
    Options options;

    if (!parseArguments(argc, argv, &options)) {
        printUsage(argv[0]);
        return 1;
    }

    Timer totalTimer;
    Timer timer;
    totalTimer.start();

    printf("\n number of thread: 1\n");

    printf("\nReading data to CPU ...\n");
    timer.start();

    Dataset data;
    int loaded;
    if (options.format == FORMAT_TXT) {
        loaded = readTxt(options.inputPath, &data);
    } 
    else {
        loaded = readBin(options.inputPath, &data);
    }
    if (!loaded) {
        return 1;
    }

    printf("  data format:         %s\n", options.format == FORMAT_TXT ? "text" : "binary");
    printf("  data type:           double\n");
    printf("  number of points:%12d\n", data.N);
    printf("  number of dimensions:%8d\n", data.d);
    printf("  number of clusters:%10d\n", data.k);
    printf("Data read, time: %.1f seconds\n", timer.stopMs() / 1000.0);

    // Centroidy: k * d liczb. Etykiety: numer klastra kazdego punktu.
    double* centroids = (double*)malloc((size_t)data.k * data.d * sizeof(double));
    int* labels = (int*)malloc((size_t)data.N * sizeof(int));
    if (centroids == NULL || labels == NULL) {
        printf("Blad: brak pamieci na centroidy lub etykiety.\n");
        free(centroids);
        free(labels);
        freeDataset(&data);
        return 1;
    }

    printf("\nComputing on %s ...\n", methodTitle(options.method));
    timer.start();

    int iterations = 0;
    if (options.method == METHOD_CPU) {
        iterations = kmeansCpu(&data, centroids, labels);
    } 
    else {
        int ok;
        if (options.method == METHOD_GPU1) {
            ok = kmeansGpu1(&data, centroids, labels, &iterations);
        } 
        else {
            ok = kmeansGpu2(&data, centroids, labels, &iterations);
        }
        if (!ok) {
            free(centroids);
            free(labels);
            freeDataset(&data);
            return 1;
        }
    }

    printf("Computation completed, time: %.1f seconds\n", timer.stopMs() / 1000.0);

    printf("\nSaving results to file ...\n");
    timer.start();

    int saved = writeResult(options.outputPath, &data, centroids, labels);
    if (saved) {
        printf("Results saved, time: %.1f seconds\n", timer.stopMs() / 1000.0);
        printf("\nTotal execution time: %.1f seconds\n", totalTimer.stopMs() / 1000.0);
    }

    free(centroids);
    free(labels);
    freeDataset(&data);
    return saved ? 0 : 1;
}