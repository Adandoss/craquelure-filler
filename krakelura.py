"""Wykrywanie i usuwanie czarnej krakelury (siatki ciemnych pęknięć farby).

Etapy algorytmu i slajdy wykładu, na których się opierają:

  1. jasność piksela: kanał V przestrzeni HSV
  2. mapa dolin (black-hat): zamknięcie(V) - V                  slajdy 112-113
  3. próg Otsu i binaryzacja z histerezą                        slajdy 103, 107
  4. czyszczenie maski: spójne fragmenty, dylatacja             slajd 111
  5. wypełnienie pęknięć tylko pod maską (filtr adaptacyjny)     slajd 96
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Parametry:
    promien: int = 3          # promień koła; większy niż połowa szerokości pęknięć
    prog_niski: float = 0.6   # dolny próg histerezy jako ułamek progu Otsu
    min_pole: int = 40        # fragmenty maski mniejsze niż tyle pikseli to szum
    dylatacja: int = 1        # o ile pikseli poszerzyć maskę; 0 przy gęstej siatce

    def __post_init__(self):
        if self.promien < 1:
            raise ValueError('promień musi wynosić co najmniej 1')
        if not 0 < self.prog_niski <= 1:
            raise ValueError('dolny próg musi leżeć w przedziale (0, 1]')
        if self.min_pole < 0 or self.dylatacja < 0:
            raise ValueError('pole i dylatacja nie mogą być ujemne')


def mapa_dolin(v, promien):
    """Black-hat. Zamknięcie (dylatacja, potem erozja) zalewa ciemne linie
    węższe niż koło o danym promieniu, więc różnica "zamknięcie - oryginał"
    jest duża tylko na wąskich, ciemnych pęknięciach."""
    rozmiar = 2 * promien + 1
    kolo = cv.getStructuringElement(cv.MORPH_ELLIPSE, (rozmiar, rozmiar))
    zamkniecie = cv.morphologyEx(v, cv.MORPH_CLOSE, kolo)
    return cv.subtract(zamkniecie, v)


def prog_otsu(dolina, minimum=5):
    """Próg Otsu liczony tylko z pikseli, w których mapa dolin coś pokazuje.
    Pozostałe piksele (prawie cały obraz) mają wartość bliską zera
    i zaniżyłyby próg. Zwraca None, jeśli na obrazie nie ma żadnych dolin."""
    wartosci = dolina[dolina > minimum]
    if wartosci.size == 0:
        return None
    prog, _ = cv.threshold(wartosci, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return prog


def histereza(slabe, silne, min_pole):
    """Zostawia te spójne fragmenty maski `slabe`, które zawierają choć jeden
    piksel `silne` i mają pole co najmniej `min_pole` pikseli."""
    liczba, etykiety, statystyki, _ = cv.connectedComponentsWithStats(
        slabe.astype(np.uint8), connectivity=8)

    # Tablica LUT (slajdy 97-98): dla każdej etykiety decyzja "zostaw / usuń".
    zostaw = np.zeros(liczba, dtype=bool)
    zostaw[np.unique(etykiety[silne])] = True
    zostaw &= statystyki[:, cv.CC_STAT_AREA] >= min_pole
    zostaw[0] = False                       # etykieta 0 to tło

    return zostaw[etykiety]


def wykryj(obraz, p=Parametry()):
    """Zwraca maskę krakelury: uint8, 255 = pęknięcie, 0 = reszta obrazu."""
    v = cv.cvtColor(obraz, cv.COLOR_BGR2HSV)[:, :, 2]
    dolina = mapa_dolin(v, p.promien)

    prog = prog_otsu(dolina)
    if prog is None:
        return np.zeros_like(v)

    # Nie sprawdzamy bezwzględnej jasności: na prawdziwych obrazach pęknięcia
    # bywają szare lub brązowe, a liczy się tylko to, że są ciemniejsze od
    # otoczenia. Tę informację niesie już mapa dolin.
    silne = dolina > prog
    slabe = dolina > p.prog_niski * prog
    maska = histereza(slabe, silne, p.min_pole).astype(np.uint8) * 255

    # Dylatacja obejmuje też rozmyte, półciemne brzegi pęknięć. Przy bardzo
    # gęstej siatce skleja jednak sąsiednie pęknięcia w plamy i wypełnienie
    # wygląda jak mozaika; wtedy lepiej 0 (maska zostaje bez zmian).
    return cv.dilate(maska, np.ones((3, 3), np.uint8), iterations=p.dylatacja)


def wypelnij(obraz, maska):
    """Filtr adaptacyjny: zmienia wyłącznie piksele z maski. Każdy z nich
    dostaje średnią ważoną swoich zdrowych sąsiadów. Pęknięcie jest
    wypełniane warstwami, od brzegu do środka."""
    wynik = obraz.astype(np.float32)
    do_wypelnienia = maska > 0
    jadro = np.array([[1, 2, 1],
                      [2, 0, 2],
                      [1, 2, 1]], dtype=np.float32)

    while do_wypelnienia.any():
        znane = (~do_wypelnienia).astype(np.float32)
        znane3 = cv.merge([znane, znane, znane])

        # Suma wartości i suma wag tylko po znanych sąsiadach.
        suma = cv.filter2D(wynik * znane3, -1, jadro)
        wagi = cv.filter2D(znane3, -1, jadro)

        # Bieżąca warstwa: piksele pęknięcia, które mają znanego sąsiada.
        brzeg = do_wypelnienia & (wagi[:, :, 0] > 0)
        if not brzeg.any():
            break                           # maska pokrywa cały obraz

        wynik[brzeg] = suma[brzeg] / wagi[brzeg]
        do_wypelnienia[brzeg] = False

    return np.clip(np.round(wynik), 0, 255).astype(np.uint8)


def usun_krakelure(obraz, p=Parametry()):
    """Zwraca parę (obraz bez krakelury, maska krakelury)."""
    maska = wykryj(obraz, p)
    return wypelnij(obraz, maska), maska
