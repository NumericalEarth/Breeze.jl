"""Render the recorded CPU initial-tendency results. Run in this directory."""
import csv
import math

results = {}
for filename, sizes in (("small.csv", [24, 48, 96]), ("c450.csv", [450])):
    with open(filename, encoding="utf8") as source:
        for row in csv.DictReader(source):
            n = int(row["N"])
            assert n in sizes
            key = n, row["precision"], row["case"], row["scheme"], row["region"], row["term"]
            assert key not in results
            assert all(math.isfinite(float(row[k])) for k in ("rms", "peak"))
            results[key] = row

def error(n, case, scheme, region, term, statistic="peak", precision="Float32"):
    return float(results[n, precision, case, scheme, region, term][statistic]) * 3600

print("# Initial horizontal momentum residuals")
print("\nArea-weighted RMS and absolute peaks in m/s per hour. The C450 row uses the frozen table. The other three sizes use their native elliptic maps. See README.md for masks, sign conventions and references.")
for case, title in (("tilt", "Tilted rotation"), ("rh4", "Rossby–Haurwitz R4")):
    print(f"\n## {title}")
    print("\nFloat32 advection errors. Face values are components. Centered values are vector magnitudes.\n")
    print("| N | Scheme | Global RMS | Corner peak | Interior peak | Centered peak | Velocity corner peak |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for n in (24, 48, 96, 450):
        for s in ("current", "old", "momentum"):
            a = [error(n,case,s,"global","advection","rms"),
                 error(n,case,s,"corner","advection"),error(n,case,s,"interior","advection"),
                 error(n,case,s,"center_global","advection"),error(n,case,s,"corner","velocity_advection")]
            print(f"| {n} | {s} | " + " | ".join(f"{v:.6g}" for v in a) + " |")
    print("\nProduction settings, C450. Each row finds its own maximum.\n")
    print("| Term | Global RMS | Corner peak | Edge peak | Interior peak | Global peak panel, i, j, component |")
    print("|---|---:|---:|---:|---:|---|")
    for term in ("ke","vorticity","divergence","continuity","split","advection","velocity_advection","coriolis","pressure","total","velocity_total"):
        row = results[450,"Float32",case,"current","global",term]
        pos = ", ".join(row[k] for k in ("panel","i","j")) + (", u" if row["component"]=="1" else ", v")
        a = [error(450,case,"current","global",term,"rms")]
        a.extend(error(450,case,"current",z,term) for z in ("corner","edge","interior"))
        print(f"| {term} | " + " | ".join(f"{v:.6g}" for v in a) + f" | {pos} |")
    print("\nNative grids, production settings, Float64 advection reference check.\n")
    for n in (24,48,96):
        a = error(n,case,"current","global","advection","rms","Float64")
        b = error(n,case,"current","corner","advection","peak","Float64")
        print(f"* C{n} global RMS {a:.6g}, corner peak {b:.6g}")
assert len(results) == 7 * 2 * 3 * 8 * 11
