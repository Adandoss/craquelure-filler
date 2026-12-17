#!/usr/bin/python3

"""Usuwa czarną krakelurę z jednego obrazu.

Przykłady:
    python usun.py obraz.jpg -o wynik.png --podglad podglad.png
    python usun.py gesta_siatka.png --dylatacja 0
"""

import argparse
import os
import sys

import cv2 as cv
import numpy as np

from krakelura import Parametry, usun_krakelure


# Na Windowsie cv.imread i cv.imwrite nie obsługują polskich znaków w ścieżce
# (np. "ZGK-materiały"). Dlatego bajty pliku czyta i zapisuje NumPy,
# a OpenCV tylko dekoduje i koduje obraz w pamięci.

def wczytaj(sciezka):
    """Zwraca obraz albo None, jeśli pliku nie da się odczytać."""
    try:
        dane = np.fromfile(sciezka, dtype=np.uint8)
        return cv.imdecode(dane, cv.IMREAD_COLOR)   # None, gdy to nie obraz
    except (OSError, cv.error):                     # brak pliku, pusty plik
        return None


def zapisz(sciezka, obraz):
    """Zwraca True, jeśli zapis się udał."""
    rozszerzenie = os.path.splitext(sciezka)[1]     # np. ".png"
    try:
        ok, dane = cv.imencode(rozszerzenie, obraz)
        if ok:
            dane.tofile(sciezka)
        return ok
    except (OSError, cv.error):     # brak katalogu lub uprawnień, nieznany format
        return False


def podglad(obraz, maska, wynik):
    """Oryginał | wykryta krakelura na czerwono | wynik."""
    zaznaczone = obraz.copy()
    zaznaczone[maska > 0] = (0, 0, 255)
    return np.hstack([obraz, zaznaczone, wynik])


def main():
    parser = argparse.ArgumentParser(
        description='Usuwanie czarnej krakelury z obrazu.')
    parser.add_argument('obraz', help='plik wejściowy')
    parser.add_argument('-o', '--wynik', default='wynik.png',
                        help='plik wynikowy (domyślnie wynik.png)')
    parser.add_argument('--podglad',
                        help='zapisz też podgląd: oryginał | maska | wynik')
    parser.add_argument('--promien', type=int, default=Parametry.promien,
                        help='większy niż połowa szerokości pęknięć w pikselach '
                             '(domyślnie %(default)s)')
    parser.add_argument('--prog-niski', type=float, default=Parametry.prog_niski,
                        help='dolny próg histerezy, 0..1; większy = mniej '
                             'zaznaczonej tekstury (domyślnie %(default)s)')
    parser.add_argument('--dylatacja', type=int, default=Parametry.dylatacja,
                        help='o ile pikseli poszerzyć maskę; 0 przy bardzo '
                             'gęstej siatce pęknięć (domyślnie %(default)s)')
    args = parser.parse_args()

    try:
        parametry = Parametry(promien=args.promien, prog_niski=args.prog_niski,
                              dylatacja=args.dylatacja)
    except ValueError as blad:
        parser.error(str(blad))

    obraz = wczytaj(args.obraz)
    if obraz is None:
        sys.exit('Nie udało się wczytać pliku ' + args.obraz)

    wynik, maska = usun_krakelure(obraz, parametry)

    procent = 100 * np.count_nonzero(maska) / maska.size
    print(f'Krakelura zajmuje {procent:.1f}% obrazu.')

    if not zapisz(args.wynik, wynik):
        sys.exit('Nie udało się zapisać pliku ' + args.wynik)
    if args.podglad and not zapisz(args.podglad, podglad(obraz, maska, wynik)):
        sys.exit('Nie udało się zapisać pliku ' + args.podglad)


if __name__ == '__main__':
    main()
