/* Filters above the pictures of all cases. Without JavaScript all cases are visible. */
;(() => {
  const list = document.querySelector('ul.cases')
  if (!list) return
  const cards = [...list.children]
  const kinds = { 0: 'no picture', 1: 'one coordinate', 2: 'two coordinates', 3: 'three coordinates' }
  const states = { solved: 'solved', missed: 'tolerance not reached', open: 'not solved', other: 'repeated, or nothing to solve' }
  const filters = [
    ['Field', 'field', (v) => v],
    ['Coordinates', 'dims', (v) => kinds[v] || v],
    ['List', 'list', (v) => v],
    ['Result', 'state', (v) => states[v]],
  ]
  const bar = document.createElement('form')
  bar.className = 'cases-filter'
  const count = document.createElement('output')
  const chosen = filters.map(([title, key, name]) => {
    const label = document.createElement('label')
    label.textContent = title
    const select = document.createElement('select')
    const values = [...new Set(cards.map((c) => c.dataset[key]))]
    select.append(new Option('all', ''), ...values.sort().map((v) => new Option(name(v), v)))
    label.append(select)
    bar.append(label)
    return [key, select]
  })
  bar.append(count)
  const show = () => {
    let n = 0
    for (const card of cards) {
      card.hidden = chosen.some(([key, select]) => select.value && card.dataset[key] !== select.value)
      n += !card.hidden
    }
    count.textContent = `${n} of ${cards.length} cases`
  }
  bar.addEventListener('change', show)
  bar.addEventListener('submit', (event) => event.preventDefault())
  list.before(bar)
  show()
})()
