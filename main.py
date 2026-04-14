from extract import extract_from_file

poems = extract_from_file("novel.txt")
for p in poems:
    print(p.show())
    print()