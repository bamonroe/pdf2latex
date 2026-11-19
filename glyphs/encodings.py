"""Fixed encodings of fonts that do not name their glyphs in the PDF: Adobe Symbol (also MathType's MT
Symbol and Microsoft's SymbolMT, whose codes the text layer gives as U+F000 + code) and the TeX maths fonts
CMSY and CMMI (and their AMS and Times-maths kin, which share the layout)."""

SYMBOL = dict(zip(range(0x20, 0x7f), " !∀#∃%&∋()∗+,−./0123456789:;<=>?≅"
                  "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠ"
                  "ΘΡΣΤΥςΩΞΨΖ[∴]⊥_‾"
                  "αβχδεφγηιϕκλμνοπ"
                  "θρστυϖωξψζ{|}∼"))
SYMBOL.update(dict(zip(range(0xa0, 0x100),
    "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓"
    "°±″≥×∝∂•÷≠≡≈…⏐⎯↵"
    "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉"
    "∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
    "◊〈®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪"
    "〉∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭")))

CMSY = dict(enumerate(
    "−⋅×∗÷⋄±∓⊕⊖⊗⊘⊙◯∘•"
    "≍≡⊆⊇≤≥⪯⪰∼≈⊂⊃≪≫≺≻"
    "←→↑↓↔↗↘≃⇐⇒⇑⇓⇔↖↙∝"
    "′∞∈∋△▽̸↦∀∃¬∅ℜℑ⊤⊥"
    "ℵ" + "".join(chr(0x1d49c + i) for i in range(26)) +
    "∪∩⊎∧∨⊢⊣⌊⌋⌈⌉{}⟨⟩|‖↕⇕\\≀"
    "√⨿∇∫⊔⊓⊑⊒§†‡¶♣♢♡♠"))
CMSY.update({0x41 + i: c for i, c in enumerate("\U0001d49cℬ\U0001d49e\U0001d49fℰℱ\U0001d4a2ℋℐ"
                                                 "\U0001d4a5\U0001d4a6ℒℳ\U0001d4a9\U0001d4aa\U0001d4ab\U0001d4acℛ"
                                                 "\U0001d4ae\U0001d4af\U0001d4b0\U0001d4b1\U0001d4b2\U0001d4b3\U0001d4b4\U0001d4b5")})

CMMI = dict(enumerate(
    "ΓΔΘΛΞΠΣΥΦΨΩαβγδϵ"
    "ζηθικλμνξπρστυϕχ"
    "ψωεϑϖϱςφ"))
CMMI.update({0x3a: ".", 0x3b: ",", 0x3c: "<", 0x3d: "/", 0x3e: ">", 0x3f: "⋆", 0x40: "∂", 0x60: "ℓ",
             0x7b: "ı", 0x7c: "ȷ", 0x7d: "℘"})

BY_FONT = (("CMSY", CMSY), ("TeX-BLSY", CMSY), ("CMMI", CMMI), ("Symbol", SYMBOL), ("MTSY", SYMBOL))


def fixed(font_name):
    """The fixed encoding for a font name, if it has one."""
    return next((table for key, table in BY_FONT if key.lower() in font_name.lower()), None)
