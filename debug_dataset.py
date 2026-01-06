# debug_dataset.py
import os
from collections import Counter

ROOT = "dataset"  # 若你的数据在别处，请修改此处路径
subsets = ["train", "test"]
suff_c = ("_c.jpg", "_c.jpeg", "_c.JPG", "_c.JPEG", "_c.png", "_c.PNG")
suff_d = ("_d.jpg", "_d.jpeg", "_d.JPG", "_d.JPEG", "_d.png", "_d.PNG")

def scan_folder(folder):
    files = sorted([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder,f))])
    return files

def find_pairs(folder):
    files = scan_folder(folder)
    pairs = []
    unmatched = []
    # build quick lookup lowercase for robust matching
    files_set = set(files)
    for f in files:
        low = f.lower()
        if low.endswith(tuple([s.lower() for s in suff_c])):
            # derive base by removing suffix (handle any of the suff_c possibilities)
            base = None
            for s in suff_c:
                if f.endswith(s):
                    base = f[:-len(s)]
                    break
            if base is None:
                continue
            # consider candidate _d with same base but any extension
            candidate_ds = [base + ext for ext in suff_d]
            found_d = None
            for cand in candidate_ds:
                if cand in files_set:
                    found_d = cand
                    break
                # try case-insensitive match
                for ff in files:
                    if ff.lower() == cand.lower():
                        found_d = ff
                        break
                if found_d:
                    break
            if found_d:
                pairs.append((f, found_d))
            else:
                unmatched.append(f)
    return pairs, unmatched

def main():
    summary = {}
    total_pairs = 0
    label_counts = Counter()
    print("Scanning dataset structure under:", ROOT)
    for subset in subsets:
        subset_dir = os.path.join(ROOT, subset)
        if not os.path.exists(subset_dir):
            print(f"  [!] Missing subset folder: {subset_dir}")
            continue
        print(f"\nSubset: {subset}")
        for cls in ["H", "L"]:
            folder = os.path.join(subset_dir, cls)
            if not os.path.exists(folder):
                print(f"  [!] Missing class folder: {folder}")
                continue
            files = scan_folder(folder)
            print(f"  Folder {folder}: total files = {len(files)} (show up to 10) -> {files[:10]}")
            pairs, unmatched = find_pairs(folder)
            print(f"    Paired samples (count) = {len(pairs)}")
            print(f"    Unmatched _c files (count) = {len(unmatched)} (show up to 10) -> {unmatched[:10]}")
            total_pairs += len(pairs)
            # label: H -> 1, L -> 0
            lab = 1 if cls == "H" else 0
            label_counts[lab] += len(pairs)

    print("\n=== Summary ===")
    print("Total paired samples across subsets:", total_pairs)
    print("Label counts (by pairs) -> {1:H, 0:L}: ", dict(label_counts))

    # Extra: find duplicates across train/test by filename base (possible leakage)
    def collect_bases(root_subset):
        bases = set()
        subset_dir = os.path.join(ROOT, root_subset)
        for cls in ["H","L"]:
            folder = os.path.join(subset_dir, cls)
            if not os.path.exists(folder):
                continue
            files = scan_folder(folder)
            for f in files:
                low = f.lower()
                for s in suff_c:
                    if low.endswith(s.lower()):
                        bases.add(f[:-len(s)])
                for s in suff_d:
                    if low.endswith(s.lower()):
                        bases.add(f[:-len(s)])
        return bases

    if all(os.path.exists(os.path.join(ROOT,s)) for s in subsets):
        bases_train = collect_bases("train")
        bases_test = collect_bases("test")
        inter = bases_train.intersection(bases_test)
        print(f"\nPotential overlapping sample bases between train/test: {len(inter)} (show up to 10) -> {list(inter)[:10]}")
    print("\nIf the Label counts above do not match your expectation, check:\n - directory names (H/L) exactly\n - file suffix conventions (_c/_d)\n - case sensitivity (.JPG vs .jpg)\n - whether files are actually in dataset/train vs another path")
    print("\nEnd of check.")

if __name__ == "__main__":
    main()
