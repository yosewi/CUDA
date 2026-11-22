// Szybki generator danych testowych dla KMeans.
//
// Kompilacja:  g++ -O2 -o gen_data tools/gen_data.cpp
// Uzycie:      ./gen_data N d k nazwa [txt]
//
// Zawsze tworzy nazwa.bin, a z opcja "txt" dodatkowo nazwa.txt (te same punkty).
// Punkty sa skupione wokol k losowych srodkow (rozklad normalny, odchylenie 10).
// Ziarno losowania jest stale, wiec te same parametry daja te same dane.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <random>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 5 && argc != 6) {
        printf("Uzycie: %s N d k nazwa [txt]\n", argv[0]);
        printf("Przyklad: %s 10000000 10 20 data/test10m\n", argv[0]);
        return 1;
    }

    const int N = atoi(argv[1]);
    const int d = atoi(argv[2]);
    const int k = atoi(argv[3]);
    const char* name = argv[4];
    const bool withTxt = (argc == 6 && strcmp(argv[5], "txt") == 0);

    if (N < 1 || d < 1 || d > 20 || k < 2 || k > 20 || k > N) {
        printf("Blad: wymagane N >= 1, d = 1..20, k = 2..20, k <= N.\n");
        return 1;
    }

    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> centerDist(-100.0, 100.0);
    std::normal_distribution<double> noise(0.0, 10.0);
    std::uniform_int_distribution<int> pickCenter(0, k - 1);

    // Srodki skupisk: k * d liczb.
    std::vector<double> centers((size_t)k * d);
    for (double& x : centers) {
        x = centerDist(rng);
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s.bin", name);
    FILE* bin = fopen(path, "wb");
    FILE* txt = NULL;
    if (withTxt) {
        snprintf(path, sizeof(path), "%s.txt", name);
        txt = fopen(path, "w");
    }
    if (bin == NULL || (withTxt && txt == NULL)) {
        printf("Blad: nie mozna utworzyc plikow wyjsciowych.\n");
        return 1;
    }

    // Naglowek: N d k (bin: 3 x int, txt: pierwsza linia).
    int header[3] = {N, d, k};
    fwrite(header, sizeof(int), 3, bin);
    if (txt) fprintf(txt, "%d %d %d\n", N, d, k);

    // Punkty po kolei (AoS), tak jak w specyfikacji formatu.
    std::vector<double> point(d);
    for (int i = 0; i < N; i++) {
        const double* c = &centers[(size_t)pickCenter(rng) * d];
        for (int j = 0; j < d; j++) {
            point[j] = c[j] + noise(rng);
        }
        fwrite(point.data(), sizeof(double), d, bin);
        if (txt) {
            for (int j = 0; j < d; j++) {
                fprintf(txt, j == 0 ? "%.6f" : " %.6f", point[j]);
            }
            fprintf(txt, "\n");
        }
    }

    fclose(bin);
    if (txt) fclose(txt);
    printf("Zapisano %s.bin%s (N=%d, d=%d, k=%d)\n", name, withTxt ? " i .txt" : "", N, d, k);
    return 0;
}