# User interface and pictures of the site

## Where things come from

* `ui-bundle.zip` is the [Antora default UI](https://gitlab.com/antora/antora-ui-default) (MPL-2.0). The only change: the colours in `css/site.css` are CSS variables with a light and a dark value.
* `supplemental/css/tabs.css` and `supplemental/js/tabs.js` come from [Asciidoctor Tabs](https://github.com/asciidoctor/asciidoctor-tabs) 1.0.0-beta.6 (MIT, Dan Allen); the colours are the variables of this site.
* Everything else in `supplemental` belongs to this project (MIT).
* `../lib/media.js` prepares pictures and films while the site is built, `supplemental/js/site-media.js` plays the films. Pages use plain `image::` and `video::` lines.
* `legends.json` says what the colours of a picture mean. The figure scripts write it; don't edit it by hand.

## How pictures look

The solution is the subject. It decides shape and colour, and nothing else on the page is as colourful or as bright.

**For engineers of high-tech machines.** In front stand the analyses of their daily work on real parts: stiffness, strength and fatigue of structures, flexures, vibrations and modes, topology optimization, flow with heat. Other problems stay in the tutorials.

**Honest.** Every picture is computed from a solution by a script in `../tools`, which also prints how far the solution is from an exact answer or a balance. Light, material and ground are scenery. Whatever is enlarged, left out or added is said beside the picture. No picture may show edges, seams or a pattern that looks like a mesh.

**A thing, not a plot.** What exists in space is drawn as an object with a body, on a ground, in soft light: `../tools/studio.py`. A plane part gets a thickness, a height becomes a surface. A chart is used where numbers are compared, not to show what something looks like.

**Light.** A large soft lamp from the left, a weak wide one from the right, a strip behind that draws the edges. Shadows and reflections are calculated by following the light (`../tools/tracer.py`). Hot things may glow. Rims and holders are warm metal, so that the field keeps the cool and the strong colours.

**Camera.** A long lens (17 to 32 degrees), from above and slightly from the side. The thing fills the frame and may run out of it if its shape stays clear. The camera stands still when the solution moves.

**Colour.** Steps that look equal are equal (OKLab), dark to bright, so that a field reads the same in grey and with colour blindness.

| Map | For |
|---|---|
| `LOAD` | stresses: a part without load keeps the colour of metal |
| `HEAT` | temperatures, pressures |
| `EMBER` | temperatures of things that glow |
| `WATER`, `TIDE` | other magnitudes, heights |
| `SIGNED` | values around zero, neutral in the middle |

**Text stays out of pictures.** Titles, captions and the meaning of colours are HTML, in the font and colour of the page, readable on a phone. Only charts carry labels at their axes, and titles if they have two panels.

**Light and dark page.** A still has a transparent background with a soft shadow, so one file fits both. A film stands on the dark stage `#0d1017` on either page. A chart has the background of the page and exists for both, as `name.webp` and `name-dark.webp`.

**Charts** come from `../tools/charts.py`, all in one style: the font and the text colours of the page, a hairline grid, lines of 2 px, at most four colours in a fixed order. They exist a second time for phones, as `name-tall.webp` and `name-tall-dark.webp`: narrow, panels below each other, letters as large as those of the text around. So a caption never says "left" or "right" of a chart; it uses the titles of the panels. Charts that move come from `moving` in the same file. They are always dark, as the films are, and exist for phones as `name-tall.mp4`.

**Motion.** Films loop without a jump, have no sound, play only while they are in view, and can be stopped. For readers who ask their system for less motion they stay still until started.

**Small pictures are made to be small.** A tile shows one thing, 16:10, without axes. It is never a cut-out of a larger figure with labels.

**Size.** Films 1280 x 800, at most about 1 MB; stills 1600 x 1000, at most about 200 kB. Pictures below the first screen load when they come into view.

## Page

System fonts, one family. Big, tight titles, text at 16 px and at most about 75 letters per line. The home page shows a result before anything else, then a few large and small tiles, then a model with its answer. The first picture may be the only one that fills the width.

## All cases in pictures

`../tools/gallery.py` solves the cases of the five lists and draws one small picture of each, `../tools/gallery.json` says what they show, and `--page` writes the cards. After a change of the solver or of a model, name the case or the list to draw it again: `python docs/tools/gallery.py elmer:angle`. All of them take several hours; `--below 60` draws the 167 that are solved within a minute. The numbers on the cards come from the result files of the lists, so run `--page` when these change.

## Try it

```console
$ python docs/tools/figures_3d.py laser          # draws the film again
$ cd docs && npm ci && npm run build             # the site is in docs/build/site
```

`STUDIO_CACHE=folder` keeps the values of the solutions between runs, `STUDIO_DRAFT=0` draws one small picture into that folder, `STUDIO_DRAFT=10` every tenth frame, `STUDIO_STILL=1` only the still picture of a film in its final quality, `STUDIO_THREADS` limits the load of the processor. Drawing needs `numba`, `shapely`, `scipy`, `Pillow` and `ffmpeg`; the guitar also needs `pyvista`.
