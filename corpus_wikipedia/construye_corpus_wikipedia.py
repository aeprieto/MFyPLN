#!/usr/bin/env python3
"""
Construye corpus.txt para MFPNL descargando extractos de la Wikipedia en español.
EJECUTAR EN UNA MÁQUINA CON INTERNET:
    python construye_corpus_wikipedia.py --mb 20 --contact "tu_email@unex.es"

Requiere solo:  pip install requests

Usa la Action API oficial (generator=random + extracts en texto plano). Es "educado"
con los servidores de Wikimedia para no acabar con un 429 (Too Many Requests):
  - User-Agent identificado CON CONTACTO REAL (lo exige la política de Wikimedia).
  - Reintentos a nivel de transporte que RESPETAN la cabecera Retry-After del 429/503.
  - Backoff exponencial y una sola petición cada vez (nunca en paralelo).
  - Parámetro maxlag=5 (si los servidores van saturados, espera en vez de insistir).
~20 MB tardan unos 15-30 minutos (más si Wikimedia nos pide esperar).
"""
import argparse, re, time, unicodedata, sys

API = "https://es.wikipedia.org/w/api.php"
CONTACTO_POR_DEFECTO = "pon_tu_email_aqui@unex.es"


def construir_sesion(contacto: str):
    """Sesión requests con User-Agent válido y reintentos que respetan Retry-After."""
    import requests
    from requests.adapters import HTTPAdapter
    try:                                   # urllib3 >= 2
        from urllib3.util.retry import Retry
    except Exception:                      # urllib3 < 2
        from requests.packages.urllib3.util.retry import Retry

    ua = (f"MFPNL-corpus-builder/2.0 (uso docente, Universidad de Extremadura; "
          f"contacto: {contacto}) python-requests")
    ses = requests.Session()
    ses.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip"})

    # allowed_methods cambió de nombre entre versiones de urllib3
    try:
        retry = Retry(total=8, connect=3, read=3, status=8,
                      backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                      respect_retry_after_header=True,
                      allowed_methods=frozenset(["GET"]), raise_on_status=False)
    except TypeError:
        retry = Retry(total=8, connect=3, read=3, status=8,
                      backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                      respect_retry_after_header=True,
                      method_whitelist=frozenset(["GET"]), raise_on_status=False)
    ad = HTTPAdapter(max_retries=retry)
    ses.mount("https://", ad); ses.mount("http://", ad)
    return ses


def limpia(texto: str) -> str:
    """Deja prosa limpia: sin cabeceras ==, sin secciones finales, espacios normalizados."""
    texto = re.split(r"\n==\s*(Referencias|Bibliograf[ií]a|Enlaces externos|V[ée]ase tambi[ée]n|Notas)\s*==",
                     texto, maxsplit=1)[0]
    texto = re.sub(r"==+[^=]*==+", " ", texto)          # cabeceras de sección
    texto = unicodedata.normalize("NFC", texto)
    texto = re.sub(r"\[\d+\]", "", texto)                # restos de notas [1]
    lineas = [l.strip() for l in texto.splitlines()]
    lineas = [l for l in lineas if len(l) > 40]          # fuera líneas cortas (listas, pies)
    texto = " ".join(lineas)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def lote_aleatorio(sesion, n=20):
    """Devuelve dict {título: extracto} de n artículos aleatorios del espacio principal."""
    r = sesion.get(API, params={
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "random", "grnnamespace": 0, "grnlimit": n,
        "prop": "extracts", "explaintext": 1, "exlimit": "max",
        "maxlag": 5}, timeout=60)
    r.raise_for_status()
    datos = r.json()
    paginas = datos.get("query", {}).get("pages", [])
    # formatversion=2 devuelve una lista; por si acaso, soportar también el dict clásico
    if isinstance(paginas, dict):
        paginas = list(paginas.values())
    return {p.get("title", ""): p.get("extract", "") for p in paginas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=20, help="tamaño objetivo en MB (10-30 recomendado)")
    ap.add_argument("--out", default="corpus.txt")
    ap.add_argument("--min_chars", type=int, default=1500, help="descartar artículos más cortos")
    ap.add_argument("--contact", default=CONTACTO_POR_DEFECTO,
                    help="email o URL de contacto para el User-Agent (lo exige Wikimedia)")
    ap.add_argument("--sleep", type=float, default=2.0, help="pausa base entre lotes, en segundos")
    ap.add_argument("--grnlimit", type=int, default=20, help="artículos por petición (<=20 anónimo)")
    args = ap.parse_args()

    if args.contact == CONTACTO_POR_DEFECTO:
        print("AVISO: usa --contact con tu email o una URL reales. Wikimedia limita (429) o bloquea\n"
              "       los User-Agent sin contacto. Ejemplo: --contact \"nombre.apellido@unex.es\"\n",
              file=sys.stderr)

    objetivo = int(args.mb * 1_000_000)
    ses = construir_sesion(args.contact)
    vistos, total, espera = set(), 0, args.sleep
    fallos_seguidos = 0

    with open(args.out, "w", encoding="utf-8") as f:
        while total < objetivo:
            try:
                lote = lote_aleatorio(ses, n=max(1, min(args.grnlimit, 20)))
                fallos_seguidos = 0
                espera = args.sleep                       # todo bien: volver a la cadencia normal
            except Exception as e:
                fallos_seguidos += 1
                # Backoff exponencial propio (los reintentos internos ya respetaron Retry-After;
                # si aun así falla, bajamos el ritmo de forma persistente).
                espera = min(espera * 2, 300)
                codigo = getattr(getattr(e, "response", None), "status_code", None)
                pista = " (Retry-After agotado; espera más larga)" if codigo == 429 else ""
                print(f"  aviso: {e}{pista} · reintento en {espera:.0f} s", file=sys.stderr)
                if fallos_seguidos >= 12:
                    print("\nDemasiados 429/errores seguidos. Tu IP está limitada temporalmente por\n"
                          "Wikimedia. Opciones: (1) espera 15-30 min y reanuda; (2) baja --mb y --grnlimit;\n"
                          "(3) usa la alternativa sin API en vivo (pídemela: volcado de Wikipedia / dataset).",
                          file=sys.stderr)
                time.sleep(espera); continue

            nuevos = 0
            for titulo, extracto in lote.items():
                if titulo in vistos or not extracto:
                    continue
                vistos.add(titulo)
                prosa = limpia(extracto)
                if len(prosa) < args.min_chars:
                    continue
                f.write(prosa + "\n\n"); f.flush()
                total += len(prosa) + 2; nuevos += 1
            print(f"  {total/1e6:6.2f}/{args.mb:.0f} MB · {len(vistos)} artículos vistos · "
                  f"+{nuevos} útiles  ", end="\r")
            time.sleep(espera)                            # pausa cortés entre lotes

    print(f"\nHECHO: {args.out} · {total/1e6:.1f} MB · colócalo junto a los notebooks de los labs.")
    print("Verificación rápida: abre Lab1_S1 con MODO_CORPUS='real' y comprueba que los sanity")
    print("checks se comportan según las notas del profesor (T_SUB=1e-4, V grande, etc.).")


if __name__ == "__main__":
    main()
