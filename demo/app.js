const $ = (id) => document.getElementById(id)
const paths = {
  forum: 'M21 14a4 4 0 0 1-4 4H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3zM7 9h10M7 13h6',
  chart: 'M4 3v17h17M9 15V9m5 6V4m5 11v-4',
  full: 'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5',
  pin: 'M15 3l6 6-3 1-4 5-1 5-9-9 5-1 5-4zM9 15l-6 6',
  edit: 'M4 16l12-12q2-2 4 0t0 4L8 20l-5 1zM14 6l4 4',
  spark: 'M10 4q0 8 8 9-8 1-8 9-1-8-8-9 7-1 8-9zM19 2v6m-3-3h6',
  send: 'M21 3L3 10l7 4 4 7zM10 14L21 3',
  sort: 'M4 6h10M4 11h7m-7 5h4M17 5v15l-4-4m4 4 4-4',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  tag: 'M3 3h9l10 10-9 9L3 12zM8 8h.1',
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.2',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  drop: 'M6 9l6 6 6-6',
  baseline: 'M4 20v-7m5 7V4m6 16V9m5 11V6',
  berturk: 'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M8 5l9 5v5',
  gemma: 'M12 2q1 9 10 10-9 1-10 10Q11 13 2 12 11 11 12 2z',
  qwen: 'M10 3l5 9H5L2 7h6zM21 11l-10 1 5-9h5l-3 5zM15 21l-6-9h10l3 5h-5zM3 14l10-2-5 9H3l3-5z',
}
function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
}
document.querySelectorAll('i').forEach((i) => (i.innerHTML = icon(i.dataset.icon)))
const models = {
  baseline: ['TF-IDF + LR', 'Logistic regression', 'TF-IDF'],
  berturk: ['BERTurk', 'Fine-tuned · 750 labels', 'BERTurk'],
  gemma: ['Gemma 2 9B', 'Ollama · 8 examples', 'Gemma'],
  qwen: ['Qwen3 8B', 'Ollama · 8 examples', 'Qwen'],
}
const entries = Object.entries(models)
let reverse = false,
  state,
  previous = '',
  example = 0
function showResults(yes) {
  $('results').hidden = !yes
  $('forum').hidden = yes
  $('forumTab').classList.toggle('active', !yes)
  $('resultsTab').classList.toggle('active', yes)
}
$('resultsTab').onclick = () => showResults(true)
$('forumTab').onclick = () => showResults(false)
$('full').onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen()
$('about').onclick = () => document.querySelector('dialog').showModal()
$('close').onclick = () => document.querySelector('dialog').close()
$('sort').onclick = () => {
  reverse = !reverse
  $('sort').innerHTML = (reverse ? 'Oldest' : 'Newest') + ' first ' + icon('sort')
  if (state) render()
}
function initials(name) {
  return name
    .split(/\s+/)
    .slice(0, 2)
    .map((word) => Array.from(word)[0])
    .join('')
    .toLocaleUpperCase('tr')
}
const username = $('username'),
  message = $('message')
username.oninput = () => {
  username.style.width = Math.max(username.value.length + 2, 6) + 'ch'
  $('mine').textContent = initials(username.value.trim() || 'Guest')
}
message.oninput = () => {
  $('length').textContent = message.value.length + ' / 500'
  message.setCustomValidity('')
}
$('example').onclick = () => {
  const examples = [
    'Boğaz manzarası için bile bu şehirde yaşanır!',
    'Trafikte böyle araba kullananlar gerçekten aptal.',
    'İki saat otobüs bekledim, bu nasıl bir düzen?',
  ]
  message.value = examples[example++ % examples.length]
  message.oninput()
  message.focus()
}
$('compose').onsubmit = async (event) => {
  event.preventDefault()
  if (!message.value.trim()) {
    message.setCustomValidity('Write a comment first.')
    return message.reportValidity()
  }
  $('send').disabled = true
  $('error').textContent = ''
  try {
    const response = await fetch('/posts', {
      method: 'POST',
      headers: { 'X-Demo': '1' },
      body: JSON.stringify({ name: username.value, text: message.value }),
    })
    if (!response.ok)
      throw Error(
        response.status === 429
          ? 'The queue is full. Try again shortly.'
          : 'Could not post. Please retry.',
      )
    message.value = ''
    message.oninput()
    if (reverse) $('sort').click()
    await refresh()
  } catch (error) {
    $('error').textContent = error.message
  } finally {
    $('send').disabled = false
  }
}
const explanationCache = new Map()
let explanationId = 0
async function explain(post, size=1) {
  const id = ++explanationId
  const cacheKey = post.created + ':' + size
  const dialog = $('explainDialog')
  if (!dialog.open) dialog.showModal()
  $('wordPanel').innerHTML = '<div class="llm-buttons" role="group" aria-label="Explanation mode"><button>Single words</button><button>Word pairs</button></div><div id="comparison"></div>'
  const tabs = dialog.querySelectorAll('.llm-buttons button')
  tabs.forEach((tab,i)=>{
    tab.setAttribute('aria-pressed',String(i+1===size))
    tab.disabled=true
    tab.onclick=()=>explain(post,i+1)
  })
  const panel = $('comparison')
  const unit = size===2 ? 'word pair' : 'word'
  panel.textContent = 'Testing each '+unit+' with BERTurk…'
  try {
    if (!explanationCache.has(cacheKey)) {
      const response = await fetch('/explain', {
        method: 'POST', headers: {'X-Demo':'1'}, body: JSON.stringify({created:post.created,size})
      })
      if (!response.ok) throw Error()
      explanationCache.set(cacheKey, await response.json())
    }
    if(id!==explanationId) return
    const {parts,message} = explanationCache.get(cacheKey)
    if (message) { panel.textContent = message; return }
    const base = post.predictions.berturk.score
    function showScore(element, value) {
      const label = value > 0.5 ? 'OFF' : 'NOT'
      const badge = document.createElement('span')
      badge.className = 'badge ' + label
      badge.textContent = label
      element.replaceChildren((100 * value).toFixed(2) + '%', badge)
    }
    panel.innerHTML = '<p>Select a '+unit+' to see what happens when BERTurk reads the comment without it. The largest change is selected first.</p><div id="words" lang="tr"></div><div class="measure">Original OFF score <b id="original"></b></div><div class="measure"><span id="removed"></span><b id="newScore"></b></div><p id="delta" aria-live="polite"></p><small>These changes measure sensitivity to wording. Removing a word can also change the meaning or grammar. The original comment stays unchanged.</small>'
    if(size===2){
      const sentence=document.createElement('p')
      sentence.textContent=post.text
      sentence.lang='tr'
      $('words').before(sentence)
      $('words').classList.add('pairs')
    }
    showScore($('original'), base)
    let best = 0, offset=0
    const buttons=parts.map(([prefix,word,suffix,value],i)=>{
      if (Math.abs(value-base)>Math.abs(parts[best][3]-base)) best=i
      const button=document.createElement('button')
      button.textContent=word
      button.onclick=()=>{
        buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)))
        $('removed').textContent='Without “'+word+'”'
        showScore($('newScore'), value)
        $('delta').textContent='Change in OFF score · '+(value>base?'+':'')+((value-base)*100).toFixed(2)+' percentage points'
      }
      if(size===2) $('words').append(button)
      else $('words').append(prefix.slice(offset),button)
      offset=prefix.length+word.length
      if(size===1 && i===parts.length-1) $('words').append(suffix)
      return button
    })
    buttons[best].click()
  } catch {
    panel.textContent='BERTurk could not finish the comparison. Close this window and try again.'
  } finally {
    tabs.forEach((tab,i)=>tab.disabled=i+1===size)
  }
}
document.querySelector('.dismiss').onclick=()=>$('explainDialog').close()
function article(post, open) {
  const card = document.createElement('article')
  const flagged = Object.values(post.predictions).some((result) => result.label === 'OFF')
  const review = flagged
    ? `<span class="review" role="status">${icon('clock')}Pending review</span>`
    : ''
  const enabled = entries.filter(([key]) =>
    post.targets ? post.targets.includes(key) : state.models[key],
  )
  const badges = enabled.map(([key, [, , name]]) => {
    const result = post.predictions[key]
    const label = result?.label || (result?.error ? 'Error' : '…')
    return `<span class="prediction">${name}<span class="badge ${label}">${label}</span></span>`
  })
  const details = enabled.map(([key, [name]]) => {
    const result = post.predictions[key]
    let detail = 'Waiting for prediction…'
    if (result?.error) detail = 'Prediction failed'
    if (result?.label)
      detail =
        (result.label === 'OFF' ? 'Offensive' : 'Not offensive') +
        (key === 'berturk' ? ' · P(OFF) ' + result.score.toFixed(3) + ' · cutoff 0.500' : '') +
        ' · ' +
        result.seconds.toFixed(2) +
        ' s'
    return `<div><b>${name}</b> · ${detail}</div>`
  })
  card.innerHTML = `<div class="row author"><b class="avatar a${((post.name.charCodeAt(1) || 0) % 3) + 1}"></b><strong></strong>${post.example ? '<small>Example</small>' : ''}${review}<time></time></div>
    <p lang="tr"></p><details><summary>${badges.join('')}${icon('drop')}</summary><div class="detail">${details.join('')}</div></details>`
  card.querySelector('strong').textContent = post.name
  card.querySelector('b').textContent = initials(post.name)
  card.querySelector('p').textContent = post.text
  card.querySelector('time').textContent = new Date(post.created * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  })
  const detail = card.querySelector('details')
  if (state.presenter && post.predictions.berturk?.label) {
    const button = document.createElement('button')
    button.className = 'explain'
    button.innerHTML = icon('chart')+'Explain BERTurk'
    button.onclick = () => explain(post)
    card.querySelector('.detail').append(button)
  }
  detail.dataset.id = post.created
  detail.open = open.has(String(post.created))
  return card
}
let sendingSwitch = false
const switches = document.querySelectorAll('[data-llm]')
function renderSelector() {
  const { selected, pending, loading, failed, presenter, available } = state
  const name = selected && models[selected][0]
  const canSwitch = presenter && selected && (available.length > 1 || failed)
  $('selector').hidden = !canSwitch
  for (const button of switches) {
    const key = button.dataset.llm
    const current = key === selected
    button.setAttribute('aria-pressed', String(current))
    button.disabled = !!(
      sendingSwitch ||
      loading ||
      pending ||
      (current && !failed) ||
      !available?.includes(key)
    )
    button.textContent = current && failed ? 'Retry ' + models[key][2] : models[key][0]
  }
  let note = 'Each active model classifies every comment independently.'
  if (loading) note = 'Preparing ' + name + '… This can take a few minutes. You can keep posting.'
  else if (failed)
    note =
      name +
      ' could not load. ' +
      (canSwitch ? 'Retry or select another model.' : 'The presenter can retry.')
  else if (canSwitch && pending) note = 'Finishing predictions before switching…'
  else if (canSwitch)
    note = 'Switch to compare the latest comment. New comments use the selected LLM.'
  $('modelNote').textContent = note
}
for (const button of switches) {
  button.onclick = async () => {
    sendingSwitch = true
    renderSelector()
    $('switchError').textContent = ''
    try {
      const response = await fetch('/switch', {
        method: 'POST',
        headers: { 'X-Demo': '1' },
        body: JSON.stringify({ key: button.dataset.llm }),
      })
      if (!response.ok) throw Error('Switch unavailable')
      await refresh()
    } catch {
      $('switchError').textContent = 'Could not switch. Wait for current predictions and try again.'
    } finally {
      sendingSwitch = false
      renderSelector()
    }
  }
}
function render() {
  renderSelector()
  $('models').innerHTML = entries
    .filter(([key]) => !state.paused?.includes(key))
    .map(([key, [name, desc]]) => {
      const status =
        key === state.selected && state.loading
          ? 'Loading'
          : key === state.selected && state.failed
            ? 'Error'
            : state.models[key]
              ? ''
              : 'Offline'
      return `<div class="model"><span class="logo ${key}">${icon(key)}</span><div>${name}<small>${desc}</small></div><span class="live ${status ? '' : 'online'}">${status}</span></div>`
    })
    .join('')
  $('bars').innerHTML = entries
    .map(([key, [name]]) => {
      const r = state.results[key]
      return `<div class="bar"><strong>${name}<small> · ${r.n_runs} runs</small></strong><div><b style="width:${r.mean * 100}%"></b></div><span>${r.mean.toFixed(3)} ± ${r.sd.toFixed(3)}</span></div>`
    })
    .join('')
  $('count').textContent = state.posts.length
  const open = new Set([...document.querySelectorAll('details[open]')].map((d) => d.dataset.id))
  const posts = reverse ? [...state.posts].reverse() : state.posts
  $('posts').replaceChildren(...posts.map((p) => article(p, open)))
}
async function refresh() {
  try {
    const response = await fetch('/state')
    const data = await response.text()
    if (data !== previous) {
      state = JSON.parse(data)
      render()
      previous = data
    }
    $('status').textContent = 'Connected'
    $('status').classList.add('online')
  } catch {
    $('status').textContent = 'Reconnecting'
    $('status').classList.remove('online')
  }
}
async function poll() {
  await refresh()
  setTimeout(poll, 1250)
}
poll()
