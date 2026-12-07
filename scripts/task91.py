import csv
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

LABEL_FILE = ROOT / "chartqa_types_from_annotations.csv"
GOLD_DIR = ROOT / "data/raw/ChartQA_Dataset/test/tables"
OUTPUT_FILE = ROOT / "chartqa_labels_with_complexity.csv"

COLUMNS = [
    "image_name",
    "chart_type",
    "n_values",
    "complexity",
    "complexity_note",
]


def count_values(path):
    missing = {
        "", "nan", "none", "null", "n/a", "na", "-", "—"
    }

    def is_missing(cell):
        return cell.strip().lower() in missing

    def is_noise(cell):
        text = cell.strip()

        # Ô trống/nan hoặc chỉ chứa dấu \
        return is_missing(text) or (
            bool(text) and set(text) == {"\\"}
        )

    with path.open(encoding="utf-8-sig", newline="") as file:
        table = [
            row for row in csv.reader(file)
            if any(cell.strip() for cell in row)
        ]

    if len(table) < 2 or len(table[0]) < 2:
        raise ValueError("Bảng thiếu header hoặc dữ liệu")

    width = len(table[0])
    count = 0

    # Nhận số thường, dấu phẩy phân cách nghìn,
    # số dạng 1e3 và hậu tố K/M/B/T.
    pattern = (
        r"([+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|"
        r"\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*([kKmMbBtT]?)"
    )

    # Bỏ hàng header.
    for line_number, row in enumerate(table[1:], start=2):
        if len(row) != width:
            raise ValueError(
                f"Dòng {line_number}: số cột không đồng nhất"
            )

        # Chỉ bỏ hàng rác nếu tên hàng bị thiếu
        # VÀ toàn bộ phần còn lại là nan/trống/dấu \.
        if is_missing(row[0]) and all(
            is_noise(cell) for cell in row[1:]
        ):
            continue

        # Bỏ cột đầu vì đó là tên hàng.
        for cell in row[1:]:
            if is_missing(cell):
                continue

            # Bỏ ký hiệu tiền tệ hoặc % ở hai đầu.
            text = cell.strip().strip("$€£¥₫₹% \t")

            match = re.fullmatch(pattern, text)

            if not match:
                raise ValueError(
                    f"Dòng {line_number}: "
                    f"cần đối chiếu ảnh, ô {cell!r}"
                )

            # Chỉ cần đếm ô số, không cần đổi M thành triệu.
            value = float(
                match.group(1).replace(",", "")
            )

            if not math.isfinite(value):
                raise ValueError(
                    f"Dòng {line_number}: "
                    f"giá trị không hợp lệ {cell!r}"
                )

            count += 1

    if count == 0:
        raise ValueError(
            "Không tìm thấy giá trị số; "
            "cần đối chiếu ảnh/bảng gold"
        )

    return count


def main():
    if not LABEL_FILE.is_file():
        raise SystemExit(f"Không tìm thấy file nhãn: {LABEL_FILE}")

    if not GOLD_DIR.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục gold: {GOLD_DIR}")

    with LABEL_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"image_name", "chart_type"}

        if not required_columns <= set(reader.fieldnames or []):
            raise SystemExit(
                "File nhãn cần có hai cột image_name và chart_type"
            )

        rows = list(reader)

    results = []
    success = 0

    for row in rows:
        result = {
            "image_name": (row.get("image_name") or "").strip(),
            "chart_type": (row.get("chart_type") or "").strip(),
            "n_values": "",
            "complexity": "",
            "complexity_note": "",
        }

        sample_id = Path(result["image_name"]).stem
        gold_path = GOLD_DIR / f"{sample_id}.csv"

        try:
            n = count_values(gold_path)

            result["n_values"] = n

            if n <= 6:
                result["complexity"] = "simple"
            elif n <= 12:
                result["complexity"] = "medium"
            else:
                result["complexity"] = "complex"

            success += 1

        except (OSError, ValueError, UnicodeError, csv.Error) as error:
            result["complexity_note"] = str(error)

        results.append(result)

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(f"Đã thêm nhãn: {success}/{len(results)} ảnh")
    print(f"Cần xem lại: {len(results) - success} ảnh")
    print("File kết quả:", OUTPUT_FILE)


if __name__ == "__main__":
    main()