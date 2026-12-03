import json
import os
import sys
import io
from pathlib import Path

import pdfplumber
import pytesseract
import fitz
from dotenv import load_dotenv
from ollama import Client
from PIL import Image

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
SCHEMA_PATH = Path(__file__).parent / "schema.json"

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD.strip('"\'')


def read_pdf_pages(path: Path) -> list[str]:
    """Возвращает список текстов (по одному на каждую страницу)."""
    pages_text = []
    
    has_text = False
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text() or ""
                pages_text.append(t)
                if len(t.strip()) > 50:
                    has_text = True
    except Exception as e:
        print(f"Ошибка pdfplumber: {e}")

    if not has_text:
        print("Текстовый слой не найден. Запускаю OCR для всех страниц")
        doc = fitz.open(path)
        pages_text = []
        
        for i, page in enumerate(doc):
            print(f"  Распознаю страницу {i+1} из {len(doc)}...")
            pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5)) 
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            page_text = pytesseract.image_to_string(img, lang="rus+eng", config="--psm 6")
            pages_text.append(page_text)
            
        doc.close()
            
    return pages_text


def extract_json_from_chunk(text: str, schema: dict, client: Client) -> list:
    """Отправляет один кусок текста в Ollama и возвращает список позиций."""
    prompt = (
        "Ты — эксперт по разбору строительных спецификаций и смет. "
        "Ниже приведен текст ОДНОЙ страницы, распознанный со скана (OCR). "
        "ВНИМАНИЕ: из-за ошибок распознавания в тексте могут быть опечатки, слипшиеся слова и искаженные буквы (например, 'носос' вместо 'насос', 'К1' вместо 'КН', 'грн' вместо 'грн').\n"
        "Твоя задача: найти в этом тексте все позиции оборудования и материалов. "
        "ОБЯЗАТЕЛЬНО исправляй очевидные ошибки OCR, опираясь на строительный контекст. "
        "Если слово искажено, но по смыслу понятно, что это за оборудование — пиши его правильно (например, 'Насос центробежный', а не 'Носос').\n"
        "Если на странице есть таблица, выдели из нее Наименование, Количество и Единицу измерения. "
        "Верни только JSON по схеме. Если на этой странице оборудования нет, верни пустой массив items.\n\n"
        f"ТЕКСТ:\n{text}"
    )
    
    try:
        resp = client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options={"temperature": 0.0},
        )
        data = json.loads(resp["message"]["content"])
        return data.get("items", [])
    except Exception as e:
        print(f"\n[Ошибка модели на одной из страниц]: {e}")
        return []


def main():
    if len(sys.argv) < 2:
        print("Использование: python pdf2json.py файл.pdf")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"Файл не найден: {pdf_path}")
        sys.exit(1)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    client = Client(host=HOST)

    print(f"Читаю {pdf_path.name}...")
    pages = read_pdf_pages(pdf_path)
    
    all_items = []
    total_pages = len(pages)

    print(f"\nВсего страниц: {total_pages}. Начинаю отправку в модель {MODEL}")
    print("Внимание: это может занять от 10 до 30 минут. Не закрывайте окно!\n")

    for i, page_text in enumerate(pages, 1):
        if len(page_text.strip()) < 50:
            continue # Пропускаем пустые страницы
            
        print(f"[{i}/{total_pages}] Отправляю страницу в модель")
        items = extract_json_from_chunk(page_text, schema, client)
        
        if items:
            print(f" Найдено позиций: {len(items)}")
            for it in items:
                it["_source_page"] = i
            all_items.extend(items)
        else:
            print("Нет данных")

    # Сохраняем результат
    final_data = {"items": all_items}
    out = pdf_path.with_suffix(".json")
    out.write_text(json.dumps(final_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nГотово! JSON сохранен: {out}")
    print(f"Всего найдено позиций: {len(all_items)}")


if __name__ == "__main__":
    main()