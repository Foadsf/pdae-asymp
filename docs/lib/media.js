'use strict'

/* Makes pictures and films of all pages behave the same, without any markup in the pages:
 *
 * - every picture gets its size (the page does not jump while it loads) and loads when it comes into view;
 * - `name-dark.webp` next to `name.webp` is shown on the dark page, `name-tall.webp` (and `name-tall-dark.webp`) or
 *   `name-tall.mp4` instead of `name.webp` or `name.mp4` on phones;
 * - a film shows its still picture, and js/site-media.js plays it while it is in view, unless the reader prefers no motion;
 * - the colours of a picture are explained below it, from docs/ui/legends.json, which the figure scripts write;
 * - what a film shows is described for readers who cannot see it, from docs/ui/films.json.
 */

const fs = require('fs')
const path = require('path')

const LEGENDS = path.join(__dirname, '..', 'ui', 'legends.json')
const FILMS = path.join(__dirname, '..', 'ui', 'films.json')

module.exports.register = function () {
  const log = this.getLogger('media')
  this.on('documentsConverted', ({ contentCatalog }) => {
    const legends = fs.existsSync(LEGENDS) ? JSON.parse(fs.readFileSync(LEGENDS, 'utf8')) : {}
    const films = fs.existsSync(FILMS) ? JSON.parse(fs.readFileSync(FILMS, 'utf8')) : {}
    const pictures = new Map(contentCatalog.findBy({ family: 'image' }).map((file) => [file.src.relative, file]))
    for (const page of contentCatalog.getPages((file) => file.out)) {
      const html = page.contents.toString()
      let first = true
      const loading = () => (first ? ((first = false), 'fetchpriority="high"') : 'loading="lazy"') + ' decoding="async"'
      const picture = (src, alt, extra = '') => {
        const name = src.slice(src.lastIndexOf('/') + 1)
        const file = pictures.get(name)
        if (!file) return `<img src="${src}" alt="${alt}"${extra}>`
        const [wide, high] = size(file.contents) || []
        const box = wide ? ` width="${wide}" height="${high}"` : ''
        const base = name.replace(/\.\w+$/, '')
        const dark = pictures.has(`${base}-dark.webp`) ? src.replace(name, `${base}-dark.webp`) : null
        const load = loading()
        const forPhones = (img, end) => {
          const tall = pictures.get(`${base}-tall${end}.webp`)
          if (!tall) return img
          const [w, h] = size(tall.contents)
          return `<picture><source media="(max-width: 700px)" srcset="${src.replace(name, tall.src.relative)}" width="${w}" height="${h}">${img}</picture>`
        }
        if (!dark) return forPhones(`<img src="${src}" alt="${alt}"${box} ${load}${extra}>`, '')
        // a hidden picture that loads lazily is never fetched
        return ['light', 'dark'].map((theme) => forPhones(`<img class="only-${theme}" src="${theme === 'dark' ? dark : src}" alt="${alt}"${box} loading="lazy" decoding="async"${extra}>`, theme === 'dark' ? '-dark' : '')).join('')
      }
      const legend = (src) => {
        const entry = legends[src.slice(src.lastIndexOf('/') + 1).replace(/(-still)?\.\w+$/, '')]
        if (!entry) return ''
        return '<div class="legends">' + entry.map(bar).join('') + '</div>'
      }
      const changed = html
        .replace(/<img src="([^"]+\.(?:webp|png|gif))" alt="([^"]*)"([^>]*)>((?:<\/a>)?)/g, (all, src, alt, rest, end) => picture(src, alt, rest) + end + legend(src))
        .replace(/<video src="([^"]+)"([^>]*)>[\s\S]*?<\/video>/g, (all, src, rest) => {
          const still = (rest.match(/poster="([^"]+)"/) || [])[1]
          if (!still) { log.warn({ file: page.src }, `no still picture for ${src}`); return all }
          const name = src.slice(src.lastIndexOf('/') + 1)
          const tall = name.replace('.mp4', '-tall.mp4')
          const onPhone = pictures.has(tall)
          const image = picture(still, films[name.replace('.mp4', '')] || '')
          const inside = onPhone
            ? `<picture><source media="(max-width: 700px)" srcset="${src.replace(name, tall.replace('.mp4', '-still.webp'))}">${image}</picture>`
            : image
          return `<div class="film">${inside}<video src="${src}"${onPhone ? ` data-tall="${src.replace(name, tall)}"` : ''} muted loop playsinline preload="none" tabindex="-1" aria-hidden="true"></video><noscript><a href="${src}">Play the film</a></noscript></div>` + legend(src)
        })
      if (changed !== html) page.contents = Buffer.from(changed)
    }
  })
}

function bar ({ label, colours, ticks }) {
  const marks = ticks.map(([place, text]) => `<span style="${place < 0.97 ? `left:${(100 * place).toFixed(1)}%` : 'right:0;transform:none'}">${text}</span>`).join('')
  return `<div class="legend"><b>${label}</b><div><i style="background:linear-gradient(90deg,${colours.join(',')})"></i><div class="ticks">${marks}</div></div></div>`
}

/** Width and height of a WebP file. */
function size (b) {
  if (b.toString('latin1', 8, 12) !== 'WEBP') return
  const kind = b.toString('latin1', 12, 16)
  if (kind === 'VP8X') return [1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3)]
  if (kind === 'VP8 ') return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff]
  if (kind === 'VP8L') { const v = b.readUInt32LE(21); return [1 + (v & 0x3fff), 1 + ((v >> 14) & 0x3fff)] }
}
