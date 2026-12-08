# Capikoma Server

El servidor de [Capikoma](https://capichan.com/capikoma), el estudio de scanlation: limpieza, traducción, letreado y revisión de manga, con IA y a mano. Es el mismo servidor que usa el oficial, para que lo instales en tu máquina o en un servidor tuyo y tengas las mismas herramientas pagando tú las APIs.

*The Capikoma server, the scanlation studio's: cleaning, translating, lettering and reviewing manga, with AI and by hand. The same server the official one runs, to run on your own machine with your own API keys.*

## Qué necesitas

- Docker y Docker Compose.
- Una carpeta para tus obras (la biblioteca).
- Para la IA (opcional): una API key de Anthropic, o de un servicio compatible con la API de Anthropic (por ejemplo DeepSeek), y una de [OpenRouter](https://openrouter.ai) para las herramientas de imagen (relleno generativo, regenerar página).
- Capishot para Linux (`capishot-cli`), que hace los PSD: ponlo en `biblioteca/tools/capishot-cli`.

## Arrancar

```sh
cp capikoma.example.toml biblioteca/capikoma.toml   # y ajústalo
cp .env.example .env                                  # y pon tus keys
docker compose up -d
```

Capikoma queda en `http://localhost:7878/capikoma/`. En la app de escritorio, en Configuración, pon esa dirección como servidor.

## Tus keys

En `.env` (o como variables del contenedor):

| Variable | Para qué |
|---|---|
| `CAPIKOMA_PASSWORD` | La contraseña de entrada. Obligatoria si el servidor es accesible desde otras máquinas. |
| `CAPIKOMA_PAID_AI=1` | Enciende las herramientas de IA (lectura, traducción, revisión, el chat de la página). |
| `ANTHROPIC_API_KEY` | Tu key de Anthropic (Claude). |
| `ANTHROPIC_BASE_URL` | Otro servicio compatible con la API de Anthropic, si no usas Anthropic directo. |
| `DEEPSEEK_API_KEY` | DeepSeek, si eliges sus modelos para traducir o para el agente. |
| `OPENROUTER_API_KEY` | OpenRouter: relleno generativo, regenerar página y la búsqueda del asistente. |
| `CAPIKOMA_OPENROUTER_BASE`, `CAPIKOMA_DEEPSEEK_BASE` | Otra dirección para esos servicios (un proxy tuyo). |

Sin Capibara configurado no hay saldos ni cobros: cada llamada la pagas tú directamente con tus keys.

## Licencia

AGPL-3.0: puedes usarlo, cambiarlo y ofrecerlo como servicio; si ofreces una versión modificada a otras personas por la red, publica tus cambios con la misma licencia. Ver [LICENSE](LICENSE).
