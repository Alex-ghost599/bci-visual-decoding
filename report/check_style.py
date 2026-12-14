"""Style checks for the report (copied from ctl-paper/paper/check_style.py; rules from its writing_style_log.md).

Usage: python report/check_style.py [report/main.tex]   (exit 1 if any hard rule fails)
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = """delve delves delving underscore underscores underscoring showcase showcases showcasing pivotal crucial
crucially intricate intricacies meticulous meticulously realm realms tapestry groundbreaking transformative
multifaceted nuanced seamless seamlessly leverage leverages leveraging harness harnessing foster fosters fostering
elucidate unveil unveils paving poised burgeoning interplay holistic invaluable noteworthy unparalleled revolutionize
streamline surpass surpasses underexplored uncharted garner illuminate encompass encompasses bolster empower
empowers propel augment facilitate facilitates utilize utilizes endeavor cutting-edge ever-evolving landscape beacon
testament notably importantly interestingly arguably undeniably comprehensive insights insight novel paradigm
framework innovative imperative compelling remarkable""".split()
PHRASES = ["not only", "but also", "serves as", "stands as", "plays a", "to the best of our knowledge",
           "it is worth noting", "it is important to note", "in today's", "rapidly evolving", "in summary",
           "in this paper, we", "our contributions"]
EM_DASH = "\u2014"


def strip(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(cite[tp]?|ref|label|input|includegraphics)\{[^}]*\}", "", tex)
    tex = re.sub(r"\$[^$]*\$", " MATH ", tex)
    tex = re.sub(r"\\begin\{(equation|table\*?|figure\*?|tabular)\}.*?\\end\{\1\}", " ", tex, flags=re.S)
    tex = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", tex)
    return tex


def main(paths):
    failed = 0
    for path in paths:
        raw = open(path).read()
        text = strip(raw)
        name = os.path.relpath(path, HERE)
        for w in WORDS:
            for m in re.finditer(r"\b" + re.escape(w) + r"\b", text, flags=re.I):
                if w == "framework" and "framework" in text[m.start() - 20:m.start()].lower():
                    continue
                print(f"{name}: word '{w}': ...{text[max(0, m.start() - 40):m.end() + 40].strip()}...")
                failed += 1
        for ph in PHRASES:
            for m in re.finditer(re.escape(ph), text, flags=re.I):
                print(f"{name}: phrase '{ph}': ...{text[max(0, m.start() - 40):m.end() + 40].strip()}...")
                failed += 1
        if EM_DASH in raw or "---" in raw:
            print(f"{name}: em dash")
            failed += 1
        if "\u201c" in raw or "\u2019" in raw or "\u2018" in raw or "\u201d" in raw:
            print(f"{name}: curly quote")
            failed += 1
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)):
            n = len(s.split())
            if n > 45:
                print(f"{name}: {n}-word sentence: {s[:90]}...")
        digits = len(re.findall(r"\d", text))
        words = len(text.split())
        print(f"{name}: {words} words, {digits} digits in prose")
    print("style: OK" if not failed else f"style: {failed} hard-rule hit(s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "main.tex"))))
