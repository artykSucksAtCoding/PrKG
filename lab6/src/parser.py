"""Разбор пользовательского ввода (числа, векторы, Seed)."""


def parse_float(text, name="значение"):
    try:
        return float(str(text).replace(",", ".").strip())
    except ValueError:
        raise ValueError("Поле «%s»: ожидается число, получено «%s»" % (name, text))


def parse_int(text, name="значение"):
    try:
        return int(str(text).strip())
    except ValueError:
        raise ValueError("Поле «%s»: ожидается целое число, получено «%s»" % (name, text))


def parse_vec3(text, name="вектор"):
    parts = str(text).replace(";", " ").replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError("Поле «%s»: нужно три числа через пробел" % name)
    return [parse_float(p, name) for p in parts]


def parse_seed(text):
    return parse_int(text, "Seed")
