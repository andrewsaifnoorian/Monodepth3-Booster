from pathlib import Path

in_file = Path(r"C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\mono-uncertainty-master\monodepth2\splits\eigen_benchmark\test_files_old.txt")  # your current file
out_file = Path(r"C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\mono-uncertainty-master\monodepth2\splits\eigen_benchmark\test_files.txt")

out_file.parent.mkdir(parents=True, exist_ok=True)

with in_file.open("r") as f_in, out_file.open("w") as f_out:
    for line in f_in:
        line = line.strip()
        if not line:
            continue
        folder, im = line.split("/", 1)   # Bathroom, im0
        idx = int(im.replace("im", ""))   # 0
        f_out.write(f"{folder} {idx} l\n")

print("Wrote:", out_file)