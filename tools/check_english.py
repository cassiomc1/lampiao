#!/usr/bin/env python3
"""Fails when a change adds Portuguese text: the codebase is English-only.

Only lines *added* between BASE and HEAD are checked (`git diff BASE...HEAD`), so the Portuguese
kept on purpose for compatibility (CLI aliases such as `--profile leve`, the `plano.json` keys,
the bridge contract) does not trip it until someone writes it again. A line that has to carry
Portuguese (a compatibility alias, test data) is allowed by putting `pt-ok` anywhere on it,
usually in a trailing comment.

A line is flagged when it has a word with a Portuguese-only letter (ã, õ, ç) or an accented
letter (á, é, í, ó, ú, â, ê, ô, à) outside a few English loanwords, two distinct common Portuguese
words, or one common Portuguese word next to a Portuguese article/preposition (do, da, em, no, ...). Optional extra texts (e.g. the PR title) are checked the same way.

Usage: python3 tools/check_english.py [--base origin/main] [--head HEAD] [--text "PR title"]...
Exit code 1 with one `path:line: words | text` per finding. Python standard library only.
"""
import argparse
import re
import subprocess
import sys

MARKER = "pt-ok"
# This file (its lexicon), generated or binary-like files, and references written by the renderer.
SKIP = re.compile(r"^tools/check_english\.py$|(^|/)(Cargo\.lock|package-lock\.json)$|^tests/golden/[^/]+/ref/|\.(png|jpg|jpeg|exr|bin|glb|ply|stl|spz|hdr|mp4|wav)$")
# Words that are English (or proper names) despite looking Portuguese.
ALLOW = {"lampião", "lampiao", "à", "bézier", "müller", "naïve", "café", "über", "señor", "résumé", "rényi", "schrödinger",
         "rämö", "gödel", "möbius", "fréchet", "poincaré", "jürgen", "léon", "élan"}
# Unambiguous, common Portuguese words (none is an English word or a usual identifier).
LEXICON = set("""
não nao também tambem então entao porque quando onde deve deveria devem pode podem precisa
para pela pelo pelos pelas com sem uma umas uns mas ou são sao está esta estão estao este esse
essa isso isto aqui agora ainda mesmo cada todos todas nenhum nenhuma sempre nunca já até depois
antes entre sobre dentro fora muito pouco mais menos maior menor primeiro último ultimo novo nova
arquivo arquivos saída saida entrada erro erros aviso avisos uso cena cenas quadro quadros objeto
objetos luz luzes sombra sombras câmera fundo chão chao parede paredes tamanho largura
altura valor valores cor cores vidro chave chaves caminho pasta lista vazio vazia falta faltando
inválido invalido esperado inesperado encontrado ignorado padrão padrao exemplo teste testes
fazer feito usa usar usado usando gera gerar gerado retorna devolve aplica aplicar calcula
grau máximo maximo mínimo minimo muito curto longo cortado escala banda lente fina profundidade campo
contorno tinta centro passe índice indice normalizado legado pontos ponto triângulo triangulos vértice
compartilhados mudou difere ajusta copiado reduzido grafo cabeça braço perna malha malhas
desenha desenho renderiza quadrado círculo raio eixo eixos fonte superfície superficie espessura
""".split())
# Portuguese articles and prepositions: weak alone, but they confirm a common word next to them.
GLUE = set("da dos das em na nas nos ao aos pra pro numa num deste desta".split())
WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
PT_LETTER = re.compile(r"[ãõçÃÕÇáéíóúâêôàÁÉÍÓÚÂÊÔÀ]")


def findings(text):
    """Portuguese words that make `text` Portuguese, or [] if it passes."""
    if MARKER in text:
        return []
    words = {w.lower() for w in WORD.findall(text)} - ALLOW
    strong = sorted(w for w in words if PT_LETTER.search(w))
    common = sorted(words & LEXICON)
    if strong:
        return strong + [w for w in common if w not in strong]
    if len(common) >= 2 or (common and words & GLUE):
        return common + sorted(words & GLUE)
    return []


def added_lines(base, head):
    """(path, line number, text) of every line added between base and head."""
    diff = subprocess.run(["git", "diff", "--no-color", "-U0", "-M", f"{base}...{head}"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
    path, line = None, 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else None
        elif raw.startswith("@@"):
            line = int(re.match(r"@@ -\S+ \+(\d+)", raw).group(1))
        elif raw.startswith("+") and path and not SKIP.search(path):
            yield path, line, raw[1:]
            line += 1
        elif raw.startswith("+"):
            line += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--text", action="append", default=[], help="extra text to check (e.g. the PR title)")
    args = ap.parse_args()
    bad = []
    for i, text in enumerate(args.text):
        if w := findings(text):
            bad.append(f"<text {i + 1}>: {', '.join(w)} | {text.strip()[:160]}")
    for path, line, text in added_lines(args.base, args.head):
        if w := findings(text):
            bad.append(f"{path}:{line}: {', '.join(w)} | {text.strip()[:160]}")
    if bad:
        print("\n".join(bad))
        print(f"\n{len(bad)} line(s) look Portuguese; the codebase is English-only. "
              f"Translate them, or add `{MARKER}` to a line that must stay Portuguese (compatibility, test data).",
              file=sys.stderr)
        return 1
    print("english: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
