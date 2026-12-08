"""Build the synthetic TRAINING set (never the test set — that one you write by hand).

Two modes:
  template  offline, rule-based, instant. Good for a first end-to-end run.
  llm       asks a commercial LLM to write a realistic WhatsApp-style message
            for a label we sample first, so the label is known by construction.
            Messages whose numbers don't appear in the text are dropped.

Usage:
  python src/generate_data.py --mode template --n 1500 --out data/train.jsonl            # v2 templates
  python src/generate_data.py --mode template --templates v1 --n 1500 --out data/train.jsonl  # first run
  python src/generate_data.py --mode llm --n 1500 --out data/train.jsonl
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from schema import INTENTS  # noqa: E402

# Which fields make sense for which intent.
FIELDS_BY_INTENT = {
    "renegociar": ["valor", "parcelas", "dia_vencimento"],
    "segunda_via": ["valor", "dia_vencimento"],
    "consultar_saldo": [],
    "contestar_cobranca": ["valor"],
    "cancelar": [],
    "outro": [],
}


def sample_label(rng):
    intent = rng.choice(INTENTS)
    label = {"intent": intent, "valor": None, "parcelas": None, "dia_vencimento": None}
    for f in FIELDS_BY_INTENT[intent]:
        if rng.random() < 0.6:  # fields are often missing in real messages
            if f == "valor":
                label[f] = float(rng.choice([rng.randint(50, 5000), round(rng.uniform(50, 5000), 2)]))
            elif f == "parcelas":
                label[f] = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 18, 24])
            elif f == "dia_vencimento":
                label[f] = rng.randint(1, 28)
    return label


# ---------- template mode ----------

def fmt_valor(v, rng):
    if v == int(v) and rng.random() < 0.5:
        return rng.choice([f"R$ {int(v)}", f"{int(v)} reais", f"R${int(v)}", f"{int(v)} conto"])
    s = f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return rng.choice([f"R$ {s}", f"R${s}", f"{s} reais"])


OPENERS = ["", "oi ", "Olá, ", "bom dia ", "boa tarde, ", "opa ", "e ai ", "Boa noite! "]
TEMPLATES = {
    "renegociar": [
        "quero parcelar minha dívida{v}{p}{d}",
        "tem como negociar o débito{v}{p}{d}?",
        "preciso fazer um acordo{v}{p}{d}",
        "consigo dividir{v}{p}{d}?",
    ],
    "segunda_via": [
        "preciso da segunda via do boleto{v}{d}",
        "me manda o boleto de novo{v}{d}",
        "perdi o boleto{v}{d}, como pego outro?",
    ],
    "consultar_saldo": ["quanto eu devo?", "qual o valor da minha dívida", "queria saber meu saldo devedor"],
    "contestar_cobranca": [
        "essa cobrança{v} tá errada",
        "não reconheço essa cobrança{v}",
        "fui cobrado{v} indevidamente",
    ],
    "cancelar": ["quero cancelar o acordo", "cancela meu plano por favor", "desejo cancelar o serviço"],
    "outro": ["qual o horário de atendimento?", "vcs tem loja física?", "obrigado", "quem é você?"],
}


def typo(text, rng, p=0.03):
    out = []
    for ch in text:
        r = rng.random()
        if ch.isalpha() and r < p:
            continue  # drop a letter
        out.append(ch)
    text = "".join(out)
    for a, b in [("você", "vc"), ("por favor", "pfv"), ("que", "q"), ("não", "nao"), ("está", "tá")]:
        if rng.random() < 0.4:
            text = text.replace(a, b)
    return text.lower() if rng.random() < 0.5 else text


def template_message(label, rng):
    v = f" de {fmt_valor(label['valor'], rng)}" if label["valor"] is not None else ""
    p = f" em {label['parcelas']}{rng.choice(['x', ' vezes', ' parcelas'])}" if label["parcelas"] is not None else ""
    d = f" com vencimento dia {label['dia_vencimento']}" if label["dia_vencimento"] is not None else ""
    t = rng.choice(TEMPLATES[label["intent"]])
    t = t.replace("{v}", v).replace("{p}", p).replace("{d}", d)
    return typo(rng.choice(OPENERS) + t, rng)


# ---------- template mode, v2 ----------
# v1 had only four tiny "outro" lines and only short chat messages. v2 adds, per the
# rules in data/LABELING.md: varied off-topic requests, look-alikes that are NOT
# segunda_via (copy of a contract or card), credit-bureau-only complaints (outro),
# unrecognised contracts and cancellation fines (contestar_cobranca), and longer
# complaint-style messages with numbers that are not fields (protocols, years, counts).

CONTEXTS = [
    "",
    "",
    "sou cliente há {anos} anos e ",
    "já liguei {n} vezes e ninguém resolve, ",
    "protocolo {proto}. ",
    "desde {ano} tenho conta com vocês e ",
    "abri reclamação semana passada (protocolo {proto}) e ",
    "falei com o atendente ontem, ",
    "estou muito insatisfeita, ",
    "pela {n}ª vez venho aqui: ",
]
# Traps from LABELING.md: the pay day and a past payment are NOT fields. Only used where
# they read naturally and cannot be mistaken for the amount in dispute.
TRAP_CONTEXTS = {
    "renegociar": ["recebo dia {payday}, ", "mês passado paguei {paid} e "],
    "segunda_via": ["recebo dia {payday}, ", "mês passado paguei {paid} e "],
    "consultar_saldo": ["recebo dia {payday}, ", "mês passado paguei {paid} e "],
    "cancelar": ["mês passado paguei {paid} e "],
    "contestar_cobranca": ["recebo dia {payday}, "],
    "outro": [],
}
CLOSINGS = ["", "", " aguardo retorno.", " obrigado.", " por favor resolvam.", " espero solução urgente."]

# Varied ways to state the fields, so no single phrase marks them.
# An existing bill's due day (segunda_via) vs a requested one (renegociar).
DUE_PHRASES = {
    "segunda_via": [" com vencimento dia {}", " que vence dia {}", " com vencimento em {}/{:02d}"],
    "renegociar": [" com vencimento dia {}", " pra todo dia {}", " vencendo no dia {}", " pro dia {}",
                   " com vencimento em {}/{:02d}"],
}
INSTALMENT_PHRASES = [" em {}x", " em {} vezes", " em {} parcelas", " em {} prestações"]

TEMPLATES_V2 = {
    "renegociar": TEMPLATES["renegociar"] + [
        "gostaria de uma proposta de acordo para quitar o débito{v}{p}{d}",
        "quero renegociar a dívida do cartão{v}{p}{d}, não consigo pagar à vista",
        "tem desconto pra pagar a dívida{v}{p}{d}?",
        "quero refazer o acordo{v}{p}{d}",
        "preciso mudar a data do acordo{v}{p}{d}",
        "meu nome está no serasa e quero fazer um acordo{v}{p}{d}",
        "quero renegociar o financiamento{v}{p}{d}",
        "dá pra parcelar o empréstimo atrasado{v}{p}{d}?",
    ],
    "segunda_via": TEMPLATES["segunda_via"] + [
        "a fatura{v}{d} não chegou, preciso dela",
        "me envia o código pix pra pagar a parcela{v}{d}",
        "não consigo emitir pelo app o boleto{v}{d}, me mandem por email",
        "preciso do código de barras da fatura{v}{d}",
        "preciso de uma cópia do boleto{v}{d}",
        "me manda a fatura do seguro{v}{d} que não chegou",
    ],
    "consultar_saldo": TEMPLATES["consultar_saldo"] + [
        "quero saber o valor total para quitação do meu contrato",
        "qual o saldo devedor atualizado do financiamento?",
        "quanto falta pagar do meu acordo?",
        "me informem o valor exato da dívida, cada atendente fala um valor",
        "quanto falta pra quitar meu empréstimo?",
        "meu nome tá no serasa, quanto eu devo pra vocês?",
    ],
    "contestar_cobranca": TEMPLATES["contestar_cobranca"] + [
        "estão me cobrando um empréstimo{v} que eu nunca contratei",
        "apareceu uma tarifa{v} na fatura que eu não autorizei",
        "já paguei essa parcela{v} e continuam cobrando",
        "cobraram multa{v} depois que eu já tinha cancelado o plano",
        "essa dívida{v} não é minha, é de outra pessoa",
        "a dívida{v} é antiga, está prescrita e continuam cobrando",
        "o valor cobrado{v} é diferente do que foi combinado no acordo",
        "cobraram um seguro{v} que eu não contratei",
        "me negativaram no serasa por uma dívida{v} que não reconheço",
        "paguei o boleto{v} e a cobrança continua aparecendo",
    ],
    "cancelar": TEMPLATES["cancelar"] + [
        "quero cancelar meu cartão de crédito e não consigo pelo app",
        "solicito o cancelamento do seguro que colocaram na minha conta",
        "quero encerrar minha conta corrente",
        "cancelem o pacote de serviços, não quero mais",
        "não reconheço esse seguro e quero que cancelem imediatamente",
        "quero cancelar o empréstimo, me arrependi dentro do prazo",
    ],
    "outro": TEMPLATES["outro"] + [
        "preciso da cópia do meu contrato",
        "quero a segunda via do cartão, o meu foi roubado",
        "meu nome continua no serasa mesmo depois de pagar tudo",
        "o aplicativo não abre desde ontem",
        "quero atualizar meu endereço e telefone no cadastro",
        "a internet está caindo toda hora",
        "o atendimento de vocês é péssimo, ninguém responde",
        "meu cartão foi bloqueado sem motivo",
        "não recebi o produto que comprei",
        "quero aumentar o limite do cartão",
        "como faço para mudar a senha do app?",
        "preciso de um comprovante de quitação para levar no banco",
        "o técnico não apareceu na visita marcada",
        "meu pix não caiu na conta",
        "quero portabilidade do meu número",
        "vocês fecham no feriado?",
        "como eu aciono o seguro do celular?",
        "o app dá erro toda vez que eu entro",
        "preciso da cópia da apólice do seguro",
    ],
}
# Short chat lines read wrong inside complaint context ("obrigado obrigado."), so they stay bare.
BARE = set(TEMPLATES["outro"]) | {"vocês fecham no feriado?"}


def template_message_v2(label, rng):
    v = f" de {fmt_valor(label['valor'], rng)}" if label["valor"] is not None else ""
    p = rng.choice(INSTALMENT_PHRASES).format(label["parcelas"]) if label["parcelas"] is not None else ""
    d = ""
    if label["dia_vencimento"] is not None:
        d = rng.choice(DUE_PHRASES[label["intent"]]).format(label["dia_vencimento"], rng.randint(1, 12))
    t = rng.choice(TEMPLATES_V2[label["intent"]])
    t = t.replace("{v}", v).replace("{p}", p).replace("{d}", d)
    if t in BARE:
        return typo(rng.choice(OPENERS) + t, rng)
    ctx = rng.choice(CONTEXTS + TRAP_CONTEXTS[label["intent"]]).format(
        anos=rng.randint(2, 20), n=rng.randint(2, 6), proto=rng.randint(10**7, 10**9), ano=rng.randint(2010, 2024),
        payday=rng.randint(1, 28), paid=fmt_valor(float(rng.randint(50, 900)), rng),
    )
    return typo(rng.choice(OPENERS) + ctx + t + rng.choice(CLOSINGS), rng)


# ---------- llm mode ----------

LLM_PROMPT = """Escreva UMA mensagem de WhatsApp de um cliente brasileiro para uma empresa de cobrança.
Fatos que a mensagem deve conter (e nenhum outro número):
{facts}
Varie o estilo: pode ter gírias, erros de digitação, abreviações, informalidade, contexto pessoal.
Responda só com a mensagem, sem aspas."""


def facts_text(label):
    lines = [f"- intenção: {label['intent']}"]
    if label["valor"] is not None:
        lines.append(f"- valor: R$ {label['valor']:.2f}")
    if label["parcelas"] is not None:
        lines.append(f"- número de parcelas: {label['parcelas']}")
    if label["dia_vencimento"] is not None:
        lines.append(f"- dia de vencimento desejado: {label['dia_vencimento']}")
    return "\n".join(lines)


def numbers_present(msg, label):
    """Cheap sanity check: every labeled number must appear in the message."""
    digits = re.sub(r"[^\d]", " ", msg.replace(".", "").replace(",", ""))
    found = set(digits.split())
    for f in ("parcelas", "dia_vencimento"):
        if label[f] is not None and str(label[f]) not in found:
            return False
    if label["valor"] is not None:
        whole = str(int(label["valor"]))
        if not any(tok.startswith(whole) for tok in found):
            return False
    return True


def llm_message(label, client, model):
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        temperature=1.0,
        messages=[{"role": "user", "content": LLM_PROMPT.format(facts=facts_text(label))}],
    )
    return resp.content[0].text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["template", "llm"], default="template")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="data/train.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--templates", choices=["v1", "v2"], default="v2",
                    help="template set for --mode template (v1 = the first published run)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    client = model = None
    if args.mode == "llm":
        import anthropic  # pip install anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        model = os.environ.get("GEN_MODEL", "claude-haiku-5-5")

    kept = dropped = 0
    with open(args.out, "w", encoding="utf-8") as f:
        while kept < args.n:
            label = sample_label(rng)
            if args.mode == "template":
                msg = (template_message_v2 if args.templates == "v2" else template_message)(label, rng)
            else:
                msg = llm_message(label, client, model)
                if not numbers_present(msg, label):
                    dropped += 1
                    continue
            f.write(json.dumps({"message": msg, "label": label}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"wrote {kept} examples to {args.out} (dropped {dropped})")


if __name__ == "__main__":
    main()
