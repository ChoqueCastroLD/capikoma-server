"""A job nobody pays for never calls a paid model.

The server starts a paid job only for someone who may spend the scan's Capikoma balance (a person with puedeGastar, an
agent's token with Gastar créditos) and runs every other job with CAPIKOMA_UNPAID=1. Each place that reads a model's key
asks here first: a free tool that would reach a paid call stops before it, with nothing spent and nothing charged."""
import os

SAID = ('Este paso usa la IA de pago de Capikoma y este trabajo no la tiene pagada: no se llamó a ningún modelo y no se '
        'cobró nada. Lánzalo desde una acción de pago, con permiso para gastar el saldo del scan.')


class Unpaid(RuntimeError):
    pass


def check():
    if os.environ.get('CAPIKOMA_UNPAID') == '1':
        raise Unpaid(SAID)
