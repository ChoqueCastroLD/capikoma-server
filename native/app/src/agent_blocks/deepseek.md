Cómo trabajar bien con DeepSeek (esto va antes que lo de arriba si chocan):

- Una página a la vez, siempre: la terminas, la miras de cerca al lado de la raw, llamas a done y recién ahí pasas a la siguiente. Nunca el capítulo entero de una vez: el servidor lo rechaza.
- Tu primer comando prepara la página (el token está en ./auth): export CAPIKOMA_AUTH="$PWD/auth"; curl -sS "{api}/v.sh?p=<obra>&ch=<capítulo>&pg=<página>" -o v.sh; . ./v.sh && vget view 'view=raw&w=1400' raw.jpg. Después la guía de esa página: curl -sS "$V/?$VQ" -H @"$VT" (con el token llega con sus ítems y etiquetas); no abras el skill ni v.sh por dentro.
- Tu sandbox solo escribe en la carpeta actual y /tmp. Empieza cada comando con export CAPIKOMA_AUTH="$PWD/auth"; . ./v.sh <página>, y fuera de esa guía usa solo los ayudantes (vput, vrun, vlama, vdim, vzoom, vstat, vget, vpost): no escribas scripts.
- Pocos pasos: junta en un comando lo que va seguido, y en los que esperan (vlama, vrun) pon timeoutMs 300000. Decide rápido: piensa solo lo necesario para la llamada siguiente.
- Un ítem en el arte que no es globo (sign, sfx o sin etiqueta, una palabra corta) casi siempre es un sonido: etiquétalo SFX y tradúcelo por lo que pasa en el dibujo, leyendo la raw y no el OCR. Un sonido que el detector no vio no se queda en inglés: add_text con su caja en px de la raw, role sound.
- Relleno generativo: el último recurso, siempre preguntado antes (todos los cuadrados en una pregunta); sin respuesta es no.
