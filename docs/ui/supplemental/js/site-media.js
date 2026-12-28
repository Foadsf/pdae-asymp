;(function () {
  'use strict'
  /* Films play while they are in view. Nothing moves by itself for readers who ask their system for less motion. */
  var still = window.matchMedia('(prefers-reduced-motion: reduce)')
  var phone = window.matchMedia('(max-width: 700px)')
  var PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg>'
  var PAUSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/></svg>'

  document.querySelectorAll('.film').forEach(function (film) {
    var video = film.querySelector('video')
    var stopped = still.matches
    var seen = false
    if (video.dataset.tall && phone.matches) video.src = video.dataset.tall
    var button = document.createElement('button')
    button.type = 'button'
    button.className = 'film-button'
    film.appendChild(button)

    function show () {
      button.innerHTML = video.paused ? PLAY : PAUSE
      button.setAttribute('aria-label', video.paused ? 'Play the film' : 'Pause the film')
      film.classList.toggle('is-paused', video.paused)
    }
    function update () {
      if (seen && !stopped) {
        var started = video.play()
        if (started) started.catch(function () {})
      } else video.pause()
    }
    button.addEventListener('click', function (event) {
      event.preventDefault()
      event.stopPropagation()
      stopped = !video.paused
      seen = true
      update()
    })
    video.addEventListener('playing', function () { film.classList.add('has-started'); show() })
    video.addEventListener('pause', show)
    show()
    new IntersectionObserver(function (entries) {
      seen = entries[entries.length - 1].isIntersecting
      update()
    }, { threshold: 0.25 }).observe(film)
  })
})()
