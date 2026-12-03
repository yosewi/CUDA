# K-means w CUDA (Projekt 1.9)

Algorytm k-means dla N punktow w d wymiarach na k klastrow, w trzech wersjach:
CPU, GPU z wlasnymi kernelami (gpu1) i GPU z Thrustem (gpu2).

## Wymagania

- karta NVIDIA z compute capability >= 7.0 (gpu1 uzywa `__match_any_sync`)
- CUDA, ktora obsluguje te karte (nvcc + Thrust, nic wiecej nie trzeba pobierac)

## Kompilacja

**Windows i Linux (CMake)** - w folderze z `CMakeLists.txt`:

```
cmake -S . -B build
cmake --build build --config Release
```

Program jest w `build\Release\KMeans.exe` (Windows, Visual Studio) albo `build/KMeans` (Linux).
Kompiluje sie pod karte w komputerze. Inna karta: dodaj `-DCMAKE_CUDA_ARCHITECTURES=75` do pierwszej komendy.

Potrzebne: CMake 3.24+, CUDA, a na Windowsie Visual Studio z C++.

**Linux (make)** - mozna tez po prostu:

```bash
make
```

`make clean` usuwa program.SS

## Uruchomienie

```bash
./KMeans data_format computation_method input_file output_file
```

- `data_format`: `txt` albo `bin`
- `computation_method`: `cpu`, `gpu1` albo `gpu2`

Przyklad:

```bash
./KMeans bin gpu1 dane.bin wynik.txt
```

Program wypisuje czasy kolejnych etapow (wczytywanie, kopiowanie, obliczenia, zapis)
i liczbe zmian w kazdej iteracji. Konczy sie, gdy zaden punkt nie zmieni klastra albo po 100 iteracjach.

## Formaty plikow

**txt:** pierwsza linia `N d k`, potem N linii po d liczb (wspolrzedne punktu).

**bin:** trzy inty `N d k`, potem N * d doubli (punkty po kolei).

Ograniczenia: N >= 1, d = 1..20, k = 2..20, k <= N.

**Wynik (txt):** najpierw k linii ze wspolrzednymi centroidow (`%10.4f`),
potem N linii z numerem klastra kazdego punktu (`%3d`, klastry od 0).

## Jak to dziala

Centroidy startowe to pierwsze k punktow. Punkty po wczytaniu sa w ukladzie SoA
(`points[j * N + i]`), zeby sasiednie watki czytaly sasiednie adresy.

**cpu** - zwykla petla: przypisanie punktow do najblizszego centroidu, potem nowe centroidy jako srednie.

**gpu1** - jeden watek = jeden punkt. Jeden kernel robi przypisanie i od razu sumowanie:
- centroidy, sumy i licznosci blok trzyma w pamieci wspoldzielonej,
- watki warpu z tym samym klastrem najpierw sumuja sie miedzy soba przez shuffle'e (`__match_any_sync` + `sumPeers`),
a do pamieci wspoldzielonej dodaje tylko jeden z nich, wiecjest tyle atomikow, ile roznych
klastrow w warpie,
- na koncu blok dodaje swoje sumy do pamieci globalnej, a maly kernel liczy srednie.

**gpu2** - kernel tylko przypisuje punkty, a nowe centroidy liczy Thrust:
- `sort_by_key` sortuje numery punktow po numerze klastra,
- `reduce_by_key` liczy licznosci i sumy wspolrzednych (`permutation_iterator` czyta wspolrzedne bez kopiowania punktow),
- maly kernel dzieli sumy przez licznosci.

W obu wersjach d jest parametrem szablonu (`assignAccumulateKernel<D>`, `assignLabelsKernel<D>`),
a odpowiednia wersje dla d z pliku wybiera rekurencja szablonow (`launchAssign<D>`, `launchLabels<D>`).
Dzieki temu wspolrzedne punktu siedza w rejestrach, a petle po d sa rozwiniete.
Puste klastry zostaja ze starym centroidem.