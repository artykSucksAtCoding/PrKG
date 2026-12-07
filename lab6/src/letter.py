"""3D-буква «П»: невыпуклый контур, выдавленный по оси Z (род 0, V - E + F = 2)."""
from generator import build_extrusion

LETTER_OUTLINE = [(-50, -50), (-25, -50), (-25, 25), (25, 25), (25, -50), (50, -50), (50, 50), (-50, 50)]


def generate_letter(depth=40.0, layers=1):
    return build_extrusion("Буква П", LETTER_OUTLINE, [], depth, 1.0, 0.0, layers, genus=0)
