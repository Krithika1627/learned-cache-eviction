import csv
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

CLUSTERS = ["cluster052", "cluster029", "cluster017"]
CAPACITIES = ["0.1", "1", "5", "10"]
ONLINE = ["FIFO", "LRU", "LFU", "Aged LFU"]

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"


def read_results(path):
    ratios = {}
    learned = []
    file = open(path, newline="")
    reader = csv.DictReader(file)
    for row in reader:
        if row["policy"] == "Learned":
            learned.append(float(row["hit_ratio"]))
        else:
            ratios[row["policy"]] = float(row["hit_ratio"])
    file.close()
    ratios["Learned"] = sum(learned) / len(learned)
    return ratios


def build_rows():
    rows = []
    for cluster in CLUSTERS:
        for tag in CAPACITIES:
            name = cluster + "_cap" + tag + "_results.csv"
            path = os.path.join(ROOT, "experiments", "results", name)
            ratios = read_results(path)

            best_name = ONLINE[0]
            for policy in ONLINE:
                if ratios[policy] > ratios[best_name]:
                    best_name = policy

            best = ratios[best_name]
            lru = ratios["LRU"]
            belady = ratios["Belady"]
            learned = ratios["Learned"]

            rows.append({
                "cluster": cluster,
                "capacity_percent": tag,
                "best_online": best_name,
                "best_online_hit_ratio": round(best, 4),
                "learned_hit_ratio": round(learned, 4),
                "belady_hit_ratio": round(belady, 4),
                "points_over_best": round(100 * (learned - best), 3),
                "gap_closed_vs_best": round(100 * (learned - best) / (belady - best), 1),
                "gap_closed_vs_lru": round(100 * (learned - lru) / (belady - lru), 1),
            })
    return rows


def build_markdown(rows):
    lookup = {}
    for row in rows:
        lookup[(row["cluster"], row["capacity_percent"])] = row

    header = "| Cluster | 0.1% | 1% | 5% | 10% |"
    divider = "|---|---|---|---|---|"

    lines = []
    lines.append("**Gap closed vs the best online policy** (Learned - best) / (Belady - best):")
    lines.append("")
    lines.append(header)
    lines.append(divider)
    for cluster in CLUSTERS:
        cells = []
        for tag in CAPACITIES:
            row = lookup[(cluster, tag)]
            cells.append(str(row["gap_closed_vs_best"]) + "%")
        lines.append("| " + cluster[-3:] + " | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("**Learned hit ratio vs the best online policy** (points gained in brackets):")
    lines.append("")
    lines.append(header)
    lines.append(divider)
    for cluster in CLUSTERS:
        cells = []
        for tag in CAPACITIES:
            row = lookup[(cluster, tag)]
            cells.append(
                "{:.4f} vs {:.4f} {} ({:+.1f})".format(
                    row["learned_hit_ratio"],
                    row["best_online_hit_ratio"],
                    row["best_online"],
                    row["points_over_best"],
                )
            )
        lines.append("| " + cluster[-3:] + " | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def update_readme(markdown):
    path = os.path.join(ROOT, "README.md")
    file = open(path, encoding="utf-8")
    text = file.read()
    file.close()

    if START_MARKER not in text or END_MARKER not in text:
        print("README markers not found. Paste the tables above by hand.")
        return

    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    new_text = text[:start] + "\n\n" + markdown + "\n\n" + text[end:]

    file = open(path, "w", encoding="utf-8")
    file.write(new_text)
    file.close()
    print("README updated.")


def main():
    rows = build_rows()

    csv_path = os.path.join(ROOT, "experiments", "summary_all_cells.csv")
    file = open(csv_path, "w", newline="")
    writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    file.close()
    print("Saved", csv_path)

    markdown = build_markdown(rows)

    md_path = os.path.join(ROOT, "experiments", "summary_tables.md")
    file = open(md_path, "w", encoding="utf-8")
    file.write(markdown + "\n")
    file.close()

    print()
    print(markdown)
    print()
    update_readme(markdown)


main()