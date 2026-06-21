<template>
  <main class="page">
    <section class="card">
      <p class="eyebrow">Realtime Qwen ASR + LLM + CosyVoice</p>
      <h1>实时语音对话 Demo</h1>
      <p class="hint">点击开始通话后持续监听，系统会在你说完并短暂停顿后自动回答；说话时可随时打断助手。</p>

      <div class="messages">
        <div v-if="userText" class="bubble user">
          <span>我说</span>
          <p>{{ userText }}</p>
        </div>
        <div v-if="answerText || isAssistantStreaming" class="bubble assistant">
          <span>助手</span>
          <p>{{ answerText }}<i v-if="isAssistantStreaming" class="cursor"></i></p>
        </div>
        <div v-if="!userText && !answerText && !isAssistantStreaming" class="empty">还没有对话，点击下方按钮开始。</div>
      </div>

      <button
        class="record-button"
        :class="{ recording: isRecording, loading: isLoading, speaking: vadState === 'speaking' }"
        :disabled="isLoading"
        @click="toggleRealtimeChat"
      >
        {{ buttonText }}
      </button>

      <p v-if="status" class="status">{{ status }}</p>
      <p v-if="error" class="error">{{ error }}</p>

      <audio ref="audioRef" controls class="audio" />
    </section>
  </main>
</template>

<script setup>
import { computed, ref } from 'vue'

const TARGET_SAMPLE_RATE = 16000
const FRAME_SIZE = 3200
const SPEAKING_THRESHOLD = 0.065
const MIN_SPEECH_MS = 2000
const FAST_SILENCE_MS = 500
const DEFAULT_SILENCE_MS = 700
const SLOW_SILENCE_MS = 1000
const MAX_SEGMENT_MS = 15000
const TYPE_INTERVAL_MS = 35

const isRecording = ref(false)
const isLoading = ref(false)
const isAssistantStreaming = ref(false)
const status = ref('')
const error = ref('')
const userText = ref('')
const answerText = ref('')
const vadState = ref('idle')
const audioRef = ref(null)

let socket = null
let audioContext = null
let mediaStream = null
let sourceNode = null
let workletNode = null
let isSocketReady = false
let isSegmentOpen = false
let isSegmentProcessing = false
let leftoverSamples = new Float32Array(0)
let speakingStartedAt = 0
let lastVoiceAt = 0
let segmentStartedAt = 0
let hasSpeechInSegment = false
let silenceThresholdMs = DEFAULT_SILENCE_MS
let textBuffer = ''
let typeTimer = null
let activeUserText = ''
let lastPlayedUserText = ''
let mediaSource = null
let sourceBuffer = null
let audioQueue = []
let audioObjectUrl = ''
let isAudioStreamOpen = false

const buttonText = computed(() => {
  if (isLoading.value) return '处理中...'
  if (isRecording.value) return '结束通话'
  return '开始通话'
})

function toggleRealtimeChat() {
  if (isRecording.value) {
    finishRealtimeChat()
  } else {
    startRealtimeChat()
  }
}

async function startRealtimeChat() {
  if (isLoading.value || isRecording.value) return
  error.value = ''
  userText.value = ''
  answerText.value = ''
  status.value = '正在连接实时语音服务...'
  isLoading.value = true
  resetVad()
  stopTyping(true)
  resetAudioStream()

  try {
    socket = new WebSocket(buildWsUrl('/api/realtime-chat'))
    socket.onmessage = handleSocketMessage
    socket.onerror = () => {
      throw new Error('WebSocket 连接失败')
    }
    await waitForSocketOpen(socket)
    isSocketReady = true
    socket.send(JSON.stringify({ type: 'start', sample_rate: TARGET_SAMPLE_RATE }))

    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    audioContext = new AudioContext()
    await audioContext.audioWorklet.addModule('/src/pcm-capture-processor.js')
    sourceNode = audioContext.createMediaStreamSource(mediaStream)
    workletNode = new AudioWorkletNode(audioContext, 'pcm-capture-processor')
    workletNode.port.onmessage = (event) => handleAudioSamples(event.data)
    sourceNode.connect(workletNode)

    isRecording.value = true
    isLoading.value = false
    status.value = '通话中：检测到你说完后会自动回答。'
  } catch (err) {
    error.value = err.message
    status.value = ''
    isLoading.value = false
    cleanupAudio()
    closeSocket()
  }
}

async function finishRealtimeChat() {
  if (!isRecording.value) return
  isRecording.value = false
  isLoading.value = true
  status.value = '正在停止通话...'
  cleanupAudio()

  if (socket && isSocketReady) {
    socket.send(JSON.stringify({ type: 'cancel' }))
    socket.send(JSON.stringify({ type: 'stop' }))
  }
}

function finishCurrentSegment() {
  if (!isRecording.value || !socket || socket.readyState !== WebSocket.OPEN) return
  if (!isSegmentOpen || isSegmentProcessing || !hasSpeechInSegment) return
  isSegmentProcessing = true
  isSegmentOpen = false
  vadState.value = 'thinking'
  socket.send(JSON.stringify({ type: 'segment_end' }))
  status.value = '已检测到停顿，正在理解你的话...'
}

function handleSocketMessage(event) {
  const data = JSON.parse(event.data)
  if (data.type === 'segment_started') {
    resetVad()
    isSegmentOpen = true
    isSegmentProcessing = false
    status.value = isRecording.value ? '正在聆听，可以直接说话。' : status.value
  } else if (data.type === 'status') {
    status.value = data.message
  } else if (data.type === 'asr_result') {
    activeUserText = normalizeText(data.user_text)
    userText.value = data.user_text
  } else if (data.type === 'llm_start') {
    answerText.value = ''
    textBuffer = ''
    isAssistantStreaming.value = true
    status.value = '助手正在思考并准备回答...'
  } else if (data.type === 'tts_start') {
    startAudioStream()
  } else if (data.type === 'tts_audio') {
    appendAudioChunk(base64ToUint8Array(data.data))
  } else if (data.type === 'llm_delta') {
    enqueueText(data.delta)
    status.value = '助手正在回答，你可以直接插话打断。'
  } else if (data.type === 'llm_result') {
    enqueueText(data.answer_text.slice(answerText.value.length + textBuffer.length))
    flushTextBuffer()
    isAssistantStreaming.value = false
  } else if (data.type === 'segment_done') {
    const doneUserText = normalizeText(data.user_text)
    userText.value = data.user_text
    answerText.value = data.answer_text
    isAssistantStreaming.value = false
    status.value = '回答完成，继续聆听。'
    if (doneUserText && doneUserText !== lastPlayedUserText && doneUserText === activeUserText) {
      lastPlayedUserText = doneUserText
    }
    endAudioStream()
  } else if (data.type === 'segment_empty') {
    status.value = '没有识别到新的有效语音，继续聆听。'
    isSegmentProcessing = false
  } else if (data.type === 'segment_duplicate') {
    status.value = '没有新的用户输入，继续聆听。'
    isSegmentProcessing = false
  } else if (data.type === 'aborted') {
    stopTyping(true)
    isAssistantStreaming.value = false
    status.value = '已打断助手，继续听你说。'
  } else if (data.type === 'stopped') {
    status.value = '通话已结束。'
    isLoading.value = false
    closeSocket()
  } else if (data.type === 'error') {
    error.value = data.message
    status.value = ''
    isLoading.value = false
    isRecording.value = false
    cleanupAudio()
    closeSocket()
  }
}

function handleAudioSamples(float32Samples) {
  if (!socket || socket.readyState !== WebSocket.OPEN || !isRecording.value) return
  const resampled = downsample(float32Samples, audioContext.sampleRate, TARGET_SAMPLE_RATE)
  updateVad(resampled)
  sendPcmChunk(resampled)
}

function updateVad(samples) {
  const now = performance.now()
  const volume = calculateRms(samples)
  const isSpeaking = volume > SPEAKING_THRESHOLD

  if (isSpeaking) {
    if (vadState.value !== 'speaking') {
      speakingStartedAt = now
      hasSpeechInSegment = true
      if (isAssistantStreaming.value || isAudioPlaying()) {
        interruptAssistant()
      }
    }
    vadState.value = 'speaking'
    lastVoiceAt = now
    status.value = '检测到你正在说话...'
    return
  }

  if (vadState.value === 'speaking') {
    const speechDuration = now - speakingStartedAt
    if (speechDuration < MIN_SPEECH_MS) return
    silenceThresholdMs = speechDuration > 3500 ? SLOW_SILENCE_MS : speechDuration < 1200 ? FAST_SILENCE_MS : DEFAULT_SILENCE_MS
    vadState.value = 'silence'
  }

  if (hasSpeechInSegment && now - lastVoiceAt >= silenceThresholdMs) {
    finishCurrentSegment()
  } else if (isSegmentOpen && now - segmentStartedAt >= MAX_SEGMENT_MS) {
    finishCurrentSegment()
  }
}

function sendPcmChunk(resampled) {
  if (!isSegmentOpen || isSegmentProcessing) return
  const merged = mergeSamples(leftoverSamples, resampled)
  let offset = 0

  while (offset + FRAME_SIZE <= merged.length) {
    const frame = merged.slice(offset, offset + FRAME_SIZE)
    socket.send(JSON.stringify({ type: 'audio', data: arrayBufferToBase64(floatTo16BitPcm(frame)) }))
    offset += FRAME_SIZE
  }

  leftoverSamples = merged.slice(offset)
}

function interruptAssistant() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: 'abort' }))
  }
  stopTyping(true)
  resetAudioStream()
  isAssistantStreaming.value = false
  if (audioRef.value) {
    audioRef.value.pause()
    audioRef.value.currentTime = 0
  }
}

function enqueueText(text) {
  textBuffer += text
  if (!typeTimer) {
    typeTimer = window.setInterval(typeNextCharacter, TYPE_INTERVAL_MS)
  }
}

function typeNextCharacter() {
  if (!textBuffer) {
    stopTyping(false)
    return
  }
  answerText.value += textBuffer.slice(0, 1)
  textBuffer = textBuffer.slice(1)
}

function flushTextBuffer() {
  answerText.value += textBuffer
  textBuffer = ''
  stopTyping(false)
}

function stopTyping(clearBuffer) {
  if (typeTimer) {
    window.clearInterval(typeTimer)
    typeTimer = null
  }
  if (clearBuffer) {
    textBuffer = ''
  }
}

function calculateRms(samples) {
  let sum = 0
  for (let index = 0; index < samples.length; index += 1) {
    sum += samples[index] * samples[index]
  }
  return Math.sqrt(sum / Math.max(1, samples.length))
}

function downsample(samples, sourceRate, targetRate) {
  if (sourceRate === targetRate) return samples
  const ratio = sourceRate / targetRate
  const outputLength = Math.floor(samples.length / ratio)
  const output = new Float32Array(outputLength)

  for (let index = 0; index < outputLength; index += 1) {
    const start = Math.floor(index * ratio)
    const end = Math.min(Math.floor((index + 1) * ratio), samples.length)
    let sum = 0
    for (let inputIndex = start; inputIndex < end; inputIndex += 1) {
      sum += samples[inputIndex]
    }
    output[index] = sum / Math.max(1, end - start)
  }

  return output
}

function mergeSamples(left, right) {
  const merged = new Float32Array(left.length + right.length)
  merged.set(left, 0)
  merged.set(right, left.length)
  return merged
}

function floatTo16BitPcm(samples) {
  const buffer = new ArrayBuffer(samples.length * 2)
  const view = new DataView(buffer)

  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]))
    view.setInt16(index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true)
  }

  return buffer
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer)
  let binary = ''
  for (let index = 0; index < bytes.length; index += 1) {
    binary += String.fromCharCode(bytes[index])
  }
  return btoa(binary)
}

function waitForSocketOpen(ws) {
  return new Promise((resolve, reject) => {
    ws.onopen = resolve
    ws.onerror = reject
  })
}

function buildWsUrl(path) {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${path}`
}

function startAudioStream() {
  resetAudioStream()
  mediaSource = new MediaSource()
  audioObjectUrl = URL.createObjectURL(mediaSource)
  audioRef.value.src = audioObjectUrl
  isAudioStreamOpen = true
  mediaSource.addEventListener('sourceopen', () => {
    sourceBuffer = mediaSource.addSourceBuffer('audio/mpeg')
    sourceBuffer.addEventListener('updateend', flushAudioQueue)
    flushAudioQueue()
  }, { once: true })
}

function appendAudioChunk(chunk) {
  if (!isAudioStreamOpen) return
  audioQueue.push(chunk)
  flushAudioQueue()
  if (audioRef.value.paused) {
    audioRef.value.play().catch(() => {})
  }
}

function flushAudioQueue() {
  if (!sourceBuffer || sourceBuffer.updating || !audioQueue.length) return
  sourceBuffer.appendBuffer(audioQueue.shift())
}

function endAudioStream() {
  isAudioStreamOpen = false
  if (!mediaSource || mediaSource.readyState !== 'open') return
  const close = () => {
    if (mediaSource && mediaSource.readyState === 'open') {
      mediaSource.endOfStream()
    }
  }
  if (sourceBuffer && sourceBuffer.updating) {
    sourceBuffer.addEventListener('updateend', close, { once: true })
  } else {
    close()
  }
}

function resetAudioStream() {
  audioQueue = []
  isAudioStreamOpen = false
  sourceBuffer = null
  if (audioRef.value) {
    audioRef.value.pause()
    audioRef.value.removeAttribute('src')
    audioRef.value.load()
  }
  if (audioObjectUrl) {
    URL.revokeObjectURL(audioObjectUrl)
    audioObjectUrl = ''
  }
  mediaSource = null
}

function base64ToUint8Array(base64) {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index)
  }
  return bytes
}

function isAudioPlaying() {
  return audioRef.value && !audioRef.value.paused && !audioRef.value.ended
}

function normalizeText(text) {
  return String(text || '').replace(/\s+/g, '')
}

function resetVad() {
  leftoverSamples = new Float32Array(0)
  speakingStartedAt = 0
  lastVoiceAt = 0
  segmentStartedAt = performance.now()
  hasSpeechInSegment = false
  silenceThresholdMs = DEFAULT_SILENCE_MS
  vadState.value = 'idle'
}

function cleanupAudio() {
  if (workletNode) {
    workletNode.disconnect()
    workletNode = null
  }
  if (sourceNode) {
    sourceNode.disconnect()
    sourceNode = null
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop())
    mediaStream = null
  }
  if (audioContext) {
    audioContext.close()
    audioContext = null
  }
}

function closeSocket() {
  isSocketReady = false
  isSegmentOpen = false
  isSegmentProcessing = false
  isAssistantStreaming.value = false
  stopTyping(true)
  resetAudioStream()
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.close()
  }
  socket = null
}
</script>
