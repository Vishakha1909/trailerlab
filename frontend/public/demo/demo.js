const player = document.querySelector('#trailer')
const note = document.querySelector('#version-note')
const buttons = [...document.querySelectorAll('[data-version]')]
const versions = {
  original: { file: './charge-original.mp4', note: 'The closing title fades and is dim near the end.' },
  revision: { file: './charge-revised.mp4', note: 'The closing title stays fully visible through the end.' },
}

for (const button of buttons) {
  button.addEventListener('click', () => {
    if (button.getAttribute('aria-pressed') === 'true') return
    const version = versions[button.dataset.version]
    const position = player.currentTime
    const wasPlaying = !player.paused && !player.ended
    player.addEventListener('loadedmetadata', () => {
      player.currentTime = Math.min(position, player.duration)
      if (wasPlaying) void player.play().catch(() => {})
    }, { once: true })
    player.src = version.file
    player.setAttribute('aria-label', `CHARGE ${button.textContent.toLowerCase()} trailer`)
    note.textContent = version.note
    for (const option of buttons) option.setAttribute('aria-pressed', String(option === button))
  })
}

document.querySelector('#jump').addEventListener('click', () => {
  player.currentTime = 17.5
  void player.play().catch(() => {})
})

const replay = document.querySelector('#replay')
const status = document.querySelector('#replay-status')
const steps = [...document.querySelectorAll('.trace li')]

replay.addEventListener('click', async () => {
  replay.disabled = true
  const delay = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 700
  try {
    for (const [index, step] of steps.entries()) {
      steps.forEach((item, order) => {
        if (order === index) item.setAttribute('aria-current', 'step')
        else item.removeAttribute('aria-current')
      })
      status.textContent = `Replay step ${index + 1} of ${steps.length}. ${step.querySelector('b').textContent}.`
      if (delay) await new Promise(resolve => window.setTimeout(resolve, delay))
    }
    steps.at(-1).removeAttribute('aria-current')
    status.textContent = 'Replay complete. Compare the saved cuts to see the revision.'
  } finally {
    replay.disabled = false
  }
})
