import sys
import os
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors

font_path = "C:\\Windows\\Fonts\\arial.ttf"
if os.path.exists(font_path):
    pdfmetrics.registerFont(TTFont('Arial', font_path))
    FONT_NAME = 'Arial'
else:
    FONT_NAME = 'Helvetica'

def build_report():
    report_path = os.path.join(os.path.dirname(__file__), "..", "lab6_report.pdf")
    doc = SimpleDocTemplate(report_path, pagesize=A4)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontName=FONT_NAME, fontSize=18, spaceAfter=12, alignment=1)
    text_style = ParagraphStyle('TextStyle', parent=styles['Normal'], fontName=FONT_NAME, fontSize=12, spaceAfter=10)

    elements = []

    elements.append(Paragraph("1. Цель и постановка задачи", title_style))
    elements.append(Paragraph(
        "Целью работы является реализация генератора процедурной 3D-детали (вариант Seed=7) "
        "и программного визуализатора с использованием 4 окон просмотра (3 ортографических и 1 перспективного).",
        text_style
    ))

    elements.append(Paragraph("2. Описание реализации", title_style))
    elements.append(Paragraph(
        "Геометрия детали строится на основе уникального Seed, определяющего число зубьев, форму отверстия и параметры закрутки. "
        "Математический аппарат реализован вручную (матрицы 4x4, однородные координаты) в модуле `renderer.py`. "
        "Использованы Numba-оптимизированные функции для операций над матрицами и векторами.",
        text_style
    ))

    elements.append(Paragraph("3. Самодиагностика (Эйлер-Пуанкаре)", title_style))
    elements.append(Paragraph(
        "Для сгенерированной детали с одним сквозным отверстием (род поверхности g=1) выполняется условие: "
        "V - E + F = 2 - 2g = 0. Проверка в реальном времени подтверждает корректность топологии сетки.",
        text_style
    ))

    elements.append(Paragraph("4. Выводы", title_style))
    elements.append(Paragraph(
        "Реализованный конвейер визуализации позволяет интерактивно исследовать 3D-объекты. "
        "Разделение на gui и renderer обеспечивает чистоту кода и легкость отладки.",
        text_style
    ))

    doc.build(elements)
    print(f"Report generated: {report_path}")

if __name__ == "__main__":
    build_report()
