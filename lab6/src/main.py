"""Точка входа. Без аргументов — GUI. --smoke-test — проверка без GUI (код возврата 0 при успехе)."""
import os
import sys


def smoke_test():
    from PIL import Image
    from scene import Scene
    import worker as wk
    s = Scene(7)
    ok = all(i["ok"] for i in s.info())
    imgs, t = wk.render_all(s)
    out = os.path.join(os.getcwd(), "smoke_out")
    os.makedirs(out, exist_ok=True)
    for k, im in imgs.items():
        Image.fromarray(im).save(os.path.join(out, k + ".png"))
    lines = ["%s: V=%d E=%d F=%d V-E+F=%d (ожидается %d)" % (i["name"], i["V"], i["E"], i["F"], i["euler"], i["expected"])
             for i in s.info()]
    lines.append("topology_ok=%s render_ms=%.0f" % (ok, t * 1000))
    with open(os.path.join(out, "result.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


def main():
    if "--smoke-test" in sys.argv:
        sys.exit(smoke_test())
    from gui import run
    run()


if __name__ == "__main__":
    main()
