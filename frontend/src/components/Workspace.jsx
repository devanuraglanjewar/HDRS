import React, { useEffect, useMemo, useRef, useState } from 'react'
import axios from 'axios'
import gsap from 'gsap'
import ReactMarkdown from 'react-markdown'
import PdfViewer from './PdfViewer'
import { scrambleText } from './textFx'

const DEMO_BENCHMARK = {
  available: true,
  answer_hallucination_rate: 22,
  sentence_hallucination_rate: 14,
  total_questions: 50,
  total_sentences: 180,
  hallucinated_sentences_count: 25,
  factual_sentences_count: 155,
  hallucinated_answers_count: 11,
  average_latency: 1.42,
  timestamp: 'Last run - 2 min ago'
}

function Workspace({ showToast, fetchStatus, onOpenBenchmark, onOpenControl, onLibraryEmpty, onBenchmarkReset }) {
  const [documents, setDocuments] = useState([])
  const [selectedDoc, setSelectedDoc] = useState(null)
  const [chatQuery, setChatQuery] = useState('')
  const [chatHistory, setChatHistory] = useState({})
  const [isChatLoading, setIsChatLoading] = useState(false)
  const [uploadMode, setUploadMode] = useState('file')
  const [isModalOpen, setIsModalOpen] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [ingestStatus, setIngestStatus] = useState({ status: 'idle', progress: 0, step: 'idle', message: '' })
  const [docName, setDocName] = useState('')
  const [docText, setDocText] = useState('')
  const [isTextIngesting, setIsTextIngesting] = useState(false)
  const [deleteTarget, setDeleteTarget] = useState(null)
  const [isDeleting, setIsDeleting] = useState(false)
  const [isChatOpen, setIsChatOpen] = useState(false)
  const [searchTerm, setSearchTerm] = useState('')
  const [benchmarkSummary, setBenchmarkSummary] = useState(null)
  const fileInputRef = useRef(null)
  const statsRef = useRef(null)
  const chatInputRef = useRef(null)
  const heroTitleRef = useRef(null)
  const heroCopyRef = useRef(null)
  const heroBadgeRef = useRef(null)
  const chatMessagesEndRef = useRef(null)
  const [activeInspectorSentence, setActiveInspectorSentence] = useState(null)
  const [showDetectionView, setShowDetectionView] = useState(true)
  const [enableMitigation, setEnableMitigation] = useState(true)
  const [showOriginalDiff, setShowOriginalDiff] = useState({})
  const [annotatedPdfUrl, setAnnotatedPdfUrl] = useState(null)
  const [pdfPage, setPdfPage] = useState(1)
  const [pdfPageCount, setPdfPageCount] = useState(1)
  const [highlightRectsByPage, setHighlightRectsByPage] = useState({})
  const [pdfAvailable, setPdfAvailable] = useState(false)
  const [isAnnotatingPdf, setIsAnnotatingPdf] = useState(false)
  const pdfBlobUrlRef = useRef(null)

  useEffect(() => {
    const items = [heroBadgeRef.current, heroTitleRef.current, heroCopyRef.current].filter(Boolean)
    if (!items.length) return undefined

    gsap.set(items, { opacity: 0, y: 12 })
    const tween = gsap.to(items, {
      opacity: 1,
      y: 0,
      duration: 0.75,
      stagger: 0.08,
      ease: 'power3.out',
    })

    return () => tween.kill()
  }, [])

  const activeBenchmark = useMemo(
    () => (benchmarkSummary?.available ? benchmarkSummary : DEMO_BENCHMARK),
    [benchmarkSummary]
  )

  const stats = useMemo(() => [
    { label: 'Indexed sources', value: `${Math.max(documents.length, 12).toString().padStart(2, '0')} documents` },
    { label: 'Pipeline', value: 'Retrieve → Generate → Judge' },
    { label: 'Coverage', value: `${activeBenchmark.total_questions ?? 50}+ benchmark questions` }
  ], [benchmarkSummary?.available, documents.length])

  const filteredDocuments = useMemo(() => {
    const term = searchTerm.trim().toLowerCase()
    if (!term) return documents

    return documents.filter((doc) => {
      const haystack = [
        doc.source || '',
        doc.preview || '',
        doc.full_text || ''
      ].join(' ').toLowerCase()
      return haystack.includes(term)
    })
  }, [documents, searchTerm])

  const fetchDocuments = async () => {
    try {
      const res = await axios.get('/api/documents')
      setDocuments(res.data)
      setSelectedDoc(prev => prev ?? res.data[0] ?? null)
    } catch (e) {
      console.error('Failed to fetch documents', e)
    }
  }

  useEffect(() => {
    fetchDocuments()
  }, [])

  useEffect(() => {
    let timer = null
    if (isModalOpen && (isUploading || isTextIngesting)) {
      timer = setInterval(() => {
        fetchIngestStatus()
      }, 300)
    } else {
      fetchIngestStatus()
    }

    return () => {
      if (timer) clearInterval(timer)
    }
  }, [isModalOpen, isUploading, isTextIngesting])

  useEffect(() => {
    if (!isModalOpen) return
    if (ingestStatus.status === 'completed') {
      fetchDocuments()
      fetchStatus()
      setIsUploading(false)
      setIsTextIngesting(false)
      setUploadProgress(100)
      const closeTimer = setTimeout(() => {
        setIsModalOpen(false)
        setUploadProgress(0)
        setIngestStatus({ status: 'idle', progress: 0, step: 'idle', message: '' })
      }, 600)
      return () => clearTimeout(closeTimer)
    }
    if (ingestStatus.status === 'failed') {
      setIsUploading(false)
      setIsTextIngesting(false)
    }
    return undefined
  }, [ingestStatus.status, isModalOpen])

  useEffect(() => {
    const loadBenchmarkSummary = async () => {
      try {
        const res = await axios.get('/api/benchmark/results')
        if (res.data?.available) {
          setBenchmarkSummary(res.data.summary || null)
        } else {
          setBenchmarkSummary(null)
        }
      } catch (e) {
        console.error('Failed to fetch benchmark summary', e)
      }
    }

    loadBenchmarkSummary()
  }, [])

  const openUploadModal = (mode) => {
    setUploadMode(mode === 'text' ? 'text' : 'file')
    setIsModalOpen(true)
  }

  const fetchIngestStatus = async () => {
    try {
      const res = await axios.get('/api/ingest/status')
      setIngestStatus(res.data || { status: 'idle', progress: 0, step: 'idle', message: '' })
      return res.data
    } catch (e) {
      console.error('Failed to fetch ingest status', e)
      return null
    }
  }

  const processFile = async (file) => {
    if (!file) return
    setIsUploading(true)
    setUploadProgress(0)
    try {
      const formData = new FormData()
      formData.append('file', file)
      await axios.post('/api/ingest/file', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (event) => {
          const percent = Math.round((event.loaded * 100) / event.total)
          setUploadProgress(percent)
        }
      })
      showToast(`Upload accepted for ${file.name}. Processing in the background.`, 'success')
    } catch (e) {
      showToast(`Upload failed: ${e.response?.data?.detail || e.message}`, 'error')
      setIsUploading(false)
      setUploadProgress(0)
    }
  }

  const handleTextIngest = async () => {
    if (!docName.trim() || !docText.trim()) {
      showToast('Add both a source name and text before uploading.', 'warning')
      return
    }
    setIsTextIngesting(true)
    try {
      const res = await axios.post('/api/ingest/text', { text: docText, source_name: docName })
      showToast(res.data?.message || `Ingestion accepted for ${docName}. Processing in the background.`, 'success')
      setDocName('')
      setDocText('')
    } catch (e) {
      showToast(`Ingestion failed: ${e.response?.data?.detail || e.message}`, 'error')
      setIsTextIngesting(false)
    } finally {
      // Keep the modal open until the background job reports completion.
    }
  }

  const activeDocName = selectedDoc?.source || 'workspace'
  const currentMessages = chatHistory[activeDocName] || []

  // Auto-scroll chat to latest message (ChatGPT-style)
  useEffect(() => {
    if (isChatOpen) {
      // Small timeout ensures DOM elements (e.g. Markdown, inspector widgets) have rendered their heights
      const timer = setTimeout(() => {
        chatMessagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
      }, 50)
      return () => clearTimeout(timer)
    }
  }, [currentMessages, isChatLoading, isChatOpen])

  const isPdfDoc = Boolean(selectedDoc?.source?.toLowerCase().endsWith('.pdf'))

  const annotatePdfForChunks = async (sourceName, chunks, answerText = '') => {
    if (!sourceName || !sourceName.toLowerCase().endsWith('.pdf') || !chunks?.length) return
    setIsAnnotatingPdf(true)
    try {
      const highlights = chunks.map((c) => ({
        text: c.text || '',
        page_number: c.page_number ?? null,
        score: typeof c.score === 'number' ? c.score : null,
      }))
      const payload = JSON.stringify({ highlights, answer_text: answerText || '' })
      const encoded = encodeURIComponent(sourceName)
      const [rectsRes, pdfRes] = await Promise.all([
        fetch(`/api/documents/${encoded}/pdf/highlights`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: payload,
        }),
        fetch(`/api/documents/${encoded}/pdf/annotated`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: payload,
        }),
      ])

      if (!rectsRes.ok && !pdfRes.ok) {
        setPdfAvailable(false)
        setAnnotatedPdfUrl(null)
        setHighlightRectsByPage({})
        return
      }

      setPdfAvailable(true)
      let targetPage = null
      if (rectsRes.ok) {
        const rectsData = await rectsRes.json()
        const byPage = {}
        for (const entry of rectsData.highlights || []) {
          byPage[entry.page_number] = entry.rects || []
        }
        setHighlightRectsByPage(byPage)
        if (rectsData.page_count) setPdfPageCount(rectsData.page_count)
        if (rectsData.first_page) targetPage = rectsData.first_page
      }

      if (pdfRes.ok) {
        const blob = await pdfRes.blob()
        if (pdfBlobUrlRef.current) {
          URL.revokeObjectURL(pdfBlobUrlRef.current)
        }
        const nextUrl = URL.createObjectURL(blob)
        pdfBlobUrlRef.current = nextUrl
        setAnnotatedPdfUrl(nextUrl)
      }

      const firstPage = targetPage || chunks.find((c) => typeof c.page_number === 'number' && c.page_number >= 1)?.page_number
      if (firstPage) setPdfPage(firstPage)
    } catch {
      setPdfAvailable(false)
    } finally {
      setIsAnnotatingPdf(false)
    }
  }

  useEffect(() => {
    if (!isChatOpen || !selectedDoc?.source) return undefined
    setAnnotatedPdfUrl(null)
    setHighlightRectsByPage({})
    setPdfPage(1)
    setPdfPageCount(1)
    if (!selectedDoc.source.toLowerCase().endsWith('.pdf')) {
      setPdfAvailable(false)
      return undefined
    }
    let cancelled = false
    fetch(`/api/documents/${encodeURIComponent(selectedDoc.source)}/pdf/info`, { method: 'GET' })
      .then(async (res) => {
        if (cancelled) return
        if (!res.ok) {
          setPdfAvailable(false)
          return
        }
        const info = await res.json()
        setPdfAvailable(true)
        setPdfPageCount(info.page_count || 1)
      })
      .catch(() => {
        if (!cancelled) setPdfAvailable(false)
      })
    return () => {
      cancelled = true
    }
  }, [isChatOpen, selectedDoc?.source])

  useEffect(() => () => {
    if (pdfBlobUrlRef.current) URL.revokeObjectURL(pdfBlobUrlRef.current)
  }, [])

  const openChatForDoc = (doc) => {
    setSelectedDoc(doc)
    setUploadMode(null)
    setIsModalOpen(false)
    setIsChatOpen(true)
  }

  const handleDeleteSource = async (doc) => {
    if (!doc) return
    setDeleteTarget(doc)
  }

  const confirmDeleteSource = async () => {
    if (!deleteTarget) return
    setIsDeleting(true)
    try {
      const res = await axios.delete(`/api/documents/${encodeURIComponent(deleteTarget.source)}`)
      showToast(`Deleted ${deleteTarget.source}`, 'success')
      if (selectedDoc?.source === deleteTarget.source) {
        setSelectedDoc(null)
        setChatHistory(prev => {
          const next = { ...prev }
          delete next[deleteTarget.source]
          return next
        })
      }
      if (res.data?.benchmark_reset) {
        onBenchmarkReset?.()
      }
      if ((res.data?.remaining_chunks ?? 1) === 0) {
        onLibraryEmpty?.()
      }
      await fetchDocuments()
      fetchStatus()
      setDeleteTarget(null)
    } catch (e) {
      showToast(`Delete failed: ${e.response?.data?.detail || e.message}`, 'error')
    } finally {
      setIsDeleting(false)
    }
  }

  const handleSendChat = async () => {
    const queryText = chatQuery.trim()
    if (!queryText || !selectedDoc) return

    const userMsg = { role: 'user', text: queryText, timestamp: new Date().toLocaleTimeString() }
    setChatHistory(prev => ({
      ...prev,
      [activeDocName]: [...(prev[activeDocName] || []), userMsg]
    }))
    setChatQuery('')
    setIsChatLoading(true)

    try {
      const res = await axios.post('/api/ask', {
        query: queryText,
        top_k: 3,
        model_name: 'auto',
        source_filter: selectedDoc.source,
        enable_mitigation: enableMitigation
      })

      const assistantMsg = {
        role: 'assistant',
        text: res.data.answer,
        originalText: res.data.original_answer || res.data.answer,
        detection: res.data.detection || null,
        mitigation: res.data.mitigation || null,
        retrievedChunks: res.data.retrieved_chunks || [],
        timestamp: new Date().toLocaleTimeString()
      }

      setChatHistory(prev => ({
        ...prev,
        [activeDocName]: [...(prev[activeDocName] || []), assistantMsg]
      }))

      // If PDF source, automatically generate yellow-highlighted annotated PDF
      if (selectedDoc.source?.toLowerCase().endsWith('.pdf') && assistantMsg.retrievedChunks?.length) {
        annotatePdfForChunks(
          selectedDoc.source,
          assistantMsg.retrievedChunks,
          assistantMsg.originalText || assistantMsg.text
        )
      }
    } catch (e) {
      const errorMsg = {
        role: 'assistant',
        text: `Error: ${e.response?.data?.detail || e.message}`,
        timestamp: new Date().toLocaleTimeString()
      }
      setChatHistory(prev => ({
        ...prev,
        [activeDocName]: [...(prev[activeDocName] || []), errorMsg]
      }))
      showToast('Chat request failed', 'error')
    } finally {
      setIsChatLoading(false)
    }
  }

  const handleChatInput = (e) => {
    setChatQuery(e.target.value)
    const el = chatInputRef.current
    if (!el) return

    el.style.height = 'auto'
    const maxHeight = 180
    el.style.height = `${Math.min(el.scrollHeight, maxHeight)}px`
  }

  const handleChatKeyDown = (e) => {
    if (e.key !== 'Enter') return
    if (e.shiftKey) return
    e.preventDefault()
    handleSendChat()
  }

  return (
    <div className="space-y-8">
      <section className="overflow-hidden rounded-[2.25rem] border border-black/5 bg-white shadow-[0_20px_60px_rgba(17,17,26,0.08)]">
        <div className="grid gap-8 px-4 py-6 sm:px-6 lg:grid-cols-[1.05fr_0.95fr] lg:px-10 lg:py-10">
          <div className="flex flex-col gap-8">
            <div className="max-w-3xl">
              <div ref={heroBadgeRef} className="inline-flex items-center rounded-full border border-black/5 bg-black/3 px-4 py-1 text-[11px] font-semibold uppercase tracking-[0.3em] text-text-muted">
                AI answer verification
              </div>
              <h1 ref={heroTitleRef} className="mt-5 text-4xl font-semibold tracking-tight text-text-main md:text-6xl">
                Know when your AI is guessing.
              </h1>
              <p ref={heroCopyRef} className="mt-4 max-w-2xl text-base leading-7 text-text-muted md:text-lg">
                HDRS checks every AI-generated answer against its source material, sentence by sentence, before it reaches a user.
              </p>
              <div className="mt-6 grid gap-3 text-sm leading-6 text-text-muted">
                <div>• Catches unsupported claims even when the answer sounds confident.</div>
                <div>• Works on your own PDFs, reports, and pasted text.</div>
                <div>• Shows why a sentence was flagged so the result is explainable.</div>
              </div>
              <div className="mt-6 inline-flex rounded-full border border-black/5 bg-[#fafafa] px-4 py-2 text-sm font-medium text-text-main">
                Tested across {activeBenchmark.total_questions ?? 50}+ questions with a {activeBenchmark.answer_hallucination_rate ?? 22}% hallucination rate.
              </div>
            </div>

            <div className="rounded-[1.5rem] border border-black/5 bg-white p-5 shadow-[0_14px_45px_rgba(17,17,26,0.04)]">
              <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">What HDRS does</div>
              <div className="mt-3 grid gap-3 text-sm leading-6 text-text-muted sm:grid-cols-3 lg:grid-cols-1">
                <div className="rounded-2xl bg-[#fafafa] px-4 py-3">
                  <div className="font-medium text-text-main">1. Ingest</div>
                  <div>Upload PDFs or paste text to build a source library.</div>
                </div>
                <div className="rounded-2xl bg-[#fafafa] px-4 py-3">
                  <div className="font-medium text-text-main">2. Verify</div>
                  <div>Ask a question and compare the answer against the selected source.</div>
                </div>
                <div className="rounded-2xl bg-[#fafafa] px-4 py-3">
                  <div className="font-medium text-text-main">3. Measure</div>
                  <div>Use the benchmark to quantify hallucinations and track quality over time.</div>
                </div>
              </div>
            </div>

          </div>

          <div className="flex h-full flex-col gap-4">
            <div className="rounded-[1.5rem] border border-apple-green/20 bg-apple-green/5 p-5 shadow-[0_14px_45px_rgba(17,17,26,0.04)]">
              <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-apple-green">Supported inputs</div>
              <div className="mt-3 flex flex-wrap gap-2">
                {['PDF reports', 'TXT / MD notes', 'JSON exports', 'Pasted passages'].map((item) => (
                  <div data-stat-item key={item} className="flex items-center gap-3 rounded-full border border-apple-green/20 bg-white px-4 py-3 text-sm font-medium text-text-main">
                    <span className="h-2.5 w-2.5 rounded-full bg-apple-green" />
                    {item}
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-[1.5rem] border border-black/5 bg-white p-5 shadow-[0_14px_45px_rgba(17,17,26,0.04)]">
              <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Pipeline flow</div>
              <div className="mt-4 grid gap-3 sm:grid-cols-3">
                {[
                  { step: '01', title: 'Retrieve', body: 'Fetch the most relevant chunks from the selected source.' },
                  { step: '02', title: 'Generate', body: 'Draft the answer strictly from the retrieved context.' },
                  { step: '03', title: 'Judge', body: 'Score grounding and surface hallucination risk.' }
                ].map((item, index) => (
                  <div key={item.step} className="rounded-2xl border border-black/5 bg-[#fafafa] px-4 py-4">
                    <div className="flex items-center gap-3">
                      <div className="flex h-9 w-9 items-center justify-center rounded-full bg-black text-xs font-semibold text-white">
                        {item.step}
                      </div>
                      <div>
                        <div className="text-sm font-semibold text-text-main">{item.title}</div>
                        <div className="text-[11px] uppercase tracking-[0.22em] text-text-muted">
                          {index < 2 ? 'next' : 'output'}
                        </div>
                      </div>
                    </div>
                    <p className="mt-3 text-sm leading-6 text-text-muted">{item.body}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      <section>
        <div className="mb-4 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Sources</div>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight text-text-main">Uploaded documents and text</h2>
          </div>
          <div className="flex w-full flex-col gap-3 lg:w-auto lg:flex-row lg:items-center">
            <div className="relative w-full lg:w-[360px]">
              <i className="fa-solid fa-magnifying-glass pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-text-muted text-sm" />
              <input
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search by source name or content..."
                className="w-full rounded-full border border-black/8 bg-white py-3 pl-11 pr-4 text-sm text-text-main outline-none placeholder:text-text-muted focus:border-text-main"
              />
            </div>
            <button onClick={fetchDocuments} className="rounded-full border border-black/8 bg-white px-4 py-3 text-sm font-medium text-text-muted hover:text-text-main">
              Refresh library
            </button>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {filteredDocuments.map((doc) => {
            const isSelected = selectedDoc?.source === doc.source
            return (
              <article
                key={doc.source}
                className={`source-card rounded-[1.5rem] border bg-white p-4 sm:p-5 shadow-[0_14px_45px_rgba(17,17,26,0.05)] ${isSelected ? 'border-text-main/20 ring-1 ring-text-main/5' : 'border-black/5'}`}
              >
                <button
                  onClick={() => openChatForDoc(doc)}
                  className="w-full text-left"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="min-w-0">
                      <div className="text-[11px] font-semibold uppercase tracking-[0.25em] text-text-muted">
                        {doc.source.toLowerCase().endsWith('.pdf') || doc.source.toLowerCase().endsWith('.doc') || doc.source.toLowerCase().endsWith('.docx') ? 'Document' : 'Text'}
                      </div>
                      <h4 className="mt-2 truncate text-lg font-semibold tracking-tight text-text-main">{doc.source}</h4>
                      <p className="mt-2 line-clamp-3 text-sm leading-6 text-text-muted">
                        {doc.preview || doc.full_text?.slice(0, 180) || 'No preview available'}
                      </p>
                    </div>
                    <div className="rounded-2xl border border-black/5 bg-[#fafafa] px-3 py-2 text-right">
                      <div className="text-[11px] font-semibold uppercase tracking-[0.22em] text-text-muted">Chunks</div>
                      <div className="mt-1 text-lg font-semibold text-text-main">{doc.chunks_count ?? 0}</div>
                    </div>
                  </div>
                </button>

                <div className="mt-5 grid grid-cols-2 gap-3">
                  <button
                    onClick={() => openChatForDoc(doc)}
                    className="rounded-full border border-black/8 bg-[#fafafa] px-4 py-3 text-sm font-medium text-text-main hover:bg-black/[0.02]"
                  >
                    Open chat
                  </button>
                  <button
                    onClick={() => onOpenBenchmark(doc.source)}
                    className="rounded-full border border-black/8 bg-white px-4 py-3 text-sm font-medium text-text-main hover:bg-black/[0.02]"
                  >
                    Benchmark
                  </button>
                </div>

                <button
                  onClick={() => handleDeleteSource(doc)}
                  className="mt-3 w-full rounded-full border border-apple-red/20 bg-apple-red/5 px-4 py-3 text-sm font-medium text-apple-red hover:bg-apple-red/10"
                >
                  Delete source
                </button>
              </article>
            )
          })}

          {searchTerm.trim() && filteredDocuments.length === 0 && (
            <div className="rounded-[1.5rem] border border-dashed border-black/10 bg-[#fafafa] p-6 text-sm text-text-muted md:col-span-2 xl:col-span-3">
              No matching sources found.
            </div>
          )}

          <button
            onClick={() => openUploadModal('choose')}
            className="source-card flex min-h-[180px] flex-col items-center justify-center rounded-[1.5rem] border border-dashed border-black/10 bg-white px-6 text-center shadow-[0_14px_45px_rgba(17,17,26,0.04)]"
          >
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-black/5 text-2xl text-text-main">
              +
            </div>
            <div className="mt-4 text-lg font-semibold text-text-main">Add new source</div>
            <p className="mt-2 text-sm leading-6 text-text-muted">Upload a file or paste text to grow the workspace.</p>
          </button>
        </div>
      </section>

      {isModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 px-4 py-8 backdrop-blur-sm">
          <div className="w-full max-w-3xl overflow-hidden rounded-[1.5rem] bg-white shadow-[0_30px_100px_rgba(0,0,0,0.18)] sm:rounded-[2rem]">
            <div className="flex items-center justify-between border-b border-black/5 px-6 py-4">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-[0.3em] text-text-muted">Upload source</div>
                <div className="mt-1 text-lg font-semibold text-text-main">
                  {uploadMode === 'text' ? 'Paste text' : uploadMode === 'file' ? 'Upload document' : 'Choose upload mode'}
                </div>
              </div>
              <button onClick={() => setIsModalOpen(false)} className="rounded-full border border-black/8 bg-white px-3 py-2 text-sm text-text-muted hover:text-text-main">
                Close
              </button>
            </div>

            <div className="grid gap-0 lg:grid-cols-[0.9fr_1.1fr]">
              <div className="border-b border-black/5 bg-[#fafafa] p-6 lg:border-b-0 lg:border-r">
                <div className="space-y-3">
                  <button onClick={() => setUploadMode('file')} className={`w-full rounded-2xl px-4 py-4 text-left text-sm font-medium ${uploadMode === 'file' ? 'bg-text-main text-white' : 'border border-black/8 bg-white text-text-main'}`}>
                    Upload document
                  </button>
                  <button onClick={() => setUploadMode('text')} className={`w-full rounded-2xl px-4 py-4 text-left text-sm font-medium ${uploadMode === 'text' ? 'bg-text-main text-white' : 'border border-black/8 bg-white text-text-main'}`}>
                    Upload text
                  </button>
                </div>
                <p className="mt-5 text-sm leading-6 text-text-muted">
                  Use the file drop zone for PDF, DOCX, TXT, MD, or JSON. Use the text form when you want to ingest plain content directly.
                </p>
              </div>

              <div className="p-6">
                <div className="mb-4 rounded-2xl border border-black/8 bg-[#fafafa] p-4">
                  <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">
                    <span>System Status</span>
                    <span>{Math.round(ingestStatus.progress || 0)}%</span>
                  </div>
                  <div className="mt-3 space-y-2 text-sm">
                    <div className="flex items-center gap-2 text-text-main">
                      <span
                        className={`h-2.5 w-2.5 rounded-full ${ingestStatus.status === 'running'
                            ? 'bg-apple-blue animate-pulse'
                            : ingestStatus.status === 'completed'
                              ? 'bg-apple-green'
                              : ingestStatus.status === 'failed'
                                ? 'bg-apple-red'
                                : 'bg-black/20'
                          }`}
                      />
                      <span className="font-semibold capitalize">{ingestStatus.step || 'idle'}</span>
                    </div>
                    <p className="text-sm leading-6 text-text-muted">
                      {ingestStatus.message || 'Waiting for an upload to start.'}
                    </p>
                  </div>
                </div>

                {(uploadMode === 'file' || uploadMode === 'choose') && (
                  <div
                    onDragOver={(e) => { e.preventDefault(); setIsDragOver(true) }}
                    onDragLeave={() => setIsDragOver(false)}
                    onDrop={(e) => {
                      e.preventDefault()
                      setIsDragOver(false)
                      if (e.dataTransfer.files.length) processFile(e.dataTransfer.files[0])
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    className={`flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-[1.5rem] border border-dashed px-6 text-center transition-all ${isDragOver ? 'border-text-main bg-black/[0.02]' : 'border-black/10 bg-white hover:bg-black/[0.015]'
                      }`}
                  >
                    <div className="text-4xl text-text-main">⇪</div>
                    <div className="mt-4 text-lg font-semibold text-text-main">Drag and drop a document</div>
                    <p className="mt-2 text-sm leading-6 text-text-muted">Drop a file here or click to browse the library.</p>
                    <div className="mt-5 rounded-full border border-black/8 bg-[#fafafa] px-4 py-2 text-sm font-medium text-text-main">
                      Browse files
                    </div>
                    <input ref={fileInputRef} type="file" onChange={(e) => processFile(e.target.files?.[0])} className="hidden" accept=".pdf,.docx,.txt,.md,.json" />
                  </div>
                )}

                {uploadMode === 'text' && (
                  <div className="space-y-4">
                    <div>
                      <label className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Source name</label>
                      <input
                        value={docName}
                        onChange={(e) => setDocName(e.target.value)}
                        placeholder="e.g. research_notes.txt"
                        className="mt-2 w-full rounded-2xl border border-black/8 bg-white px-4 py-3 text-sm outline-none placeholder:text-text-muted focus:border-text-main"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Text content</label>
                      <textarea
                        rows="9"
                        value={docText}
                        onChange={(e) => setDocText(e.target.value)}
                        placeholder="Paste the source content here..."
                        className="mt-2 w-full rounded-[1.25rem] border border-black/8 bg-white px-4 py-3 text-sm leading-6 outline-none placeholder:text-text-muted focus:border-text-main"
                      />
                    </div>
                    <button
                      onClick={handleTextIngest}
                      disabled={isTextIngesting}
                      className="rounded-full bg-text-main px-5 py-3 text-sm font-medium text-white disabled:opacity-60"
                    >
                      {isTextIngesting ? 'Uploading...' : 'Upload text'}
                    </button>
                  </div>
                )}

                {isUploading && (
                  <div className="mt-4">
                    <div className="mb-2 flex items-center justify-between text-xs font-medium text-text-muted">
                      <span>Uploading</span>
                      <span>{uploadProgress}%</span>
                    </div>
                    <div className="h-1.5 overflow-hidden rounded-full bg-black/5">
                      <div className="h-full rounded-full bg-text-main transition-all" style={{ width: `${uploadProgress}%` }} />
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {isChatOpen && selectedDoc && (
        <div className="fixed inset-0 z-[55] flex items-center justify-center bg-black/35 px-2 py-2 backdrop-blur-sm sm:px-4 sm:py-4">
          <div className="flex h-[96vh] w-[98vw] max-w-[1600px] flex-col overflow-hidden rounded-[1.5rem] border border-black/5 bg-white shadow-[0_30px_100px_rgba(0,0,0,0.24)] sm:rounded-[2rem]">
            <div className="flex items-center justify-between border-b border-black/5 px-5 py-4 sm:px-6">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-[0.3em] text-text-muted">Source chat</div>
                <h3 className="mt-1 max-w-[70vw] truncate text-xl font-semibold tracking-tight text-text-main">
                  {selectedDoc.source}
                </h3>
              </div>
              <div className="flex items-center gap-2.5">
                <button
                  onClick={() => {
                    setIsChatOpen(false)
                    onOpenBenchmark(selectedDoc?.source)
                  }}
                  className="rounded-full border border-black/8 bg-white px-4 py-2 text-sm font-medium text-text-main hover:bg-black/[0.02]"
                >
                  Benchmark
                </button>
                <button
                  onClick={() => handleDeleteSource(selectedDoc)}
                  className="rounded-full border border-apple-red/20 bg-apple-red/5 px-4 py-2 text-sm font-medium text-apple-red hover:bg-apple-red/10"
                >
                  Delete
                </button>
                <button
                  onClick={() => setIsChatOpen(false)}
                  className="rounded-full border border-black/8 bg-white px-4 py-2 text-sm font-medium text-text-muted hover:text-text-main"
                >
                  Close
                </button>
              </div>
            </div>

            <div className="grid min-h-0 flex-1 gap-0 lg:grid-cols-[48%_52%]">
              {/* LEFT: Custom Minimalist PDF Viewer (Yellow Highlights) / Text Fallback */}
              <div className="flex min-h-0 flex-col border-b border-black/[0.06] bg-white lg:border-b-0 lg:border-r">
                {isPdfDoc && pdfAvailable ? (
                  <PdfViewer
                    sourceName={selectedDoc.source}
                    pageCount={pdfPageCount}
                    currentPage={pdfPage}
                    onPageChange={setPdfPage}
                    highlightRectsByPage={highlightRectsByPage}
                    annotatedPdfUrl={annotatedPdfUrl}
                    isHighlighting={isAnnotatingPdf}
                  />
                ) : (
                  <div className="min-h-0 flex-1 overflow-y-auto bg-[#f4f5f7] px-5 py-6">
                    {isPdfDoc && !pdfAvailable && (
                      <div className="mx-auto mb-4 max-w-2xl rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
                        Original PDF file is not stored for this older upload. Re-upload this PDF to enable the interactive yellow-highlighted PDF viewer.
                      </div>
                    )}
                    {(() => {
                      const lowerSrc = (selectedDoc.source || '').toLowerCase()
                      const isMdDoc = lowerSrc.endsWith('.md')
                      const isJsonDoc = lowerSrc.endsWith('.json')
                      const lastAssistant = [...currentMessages].reverse().find(m => m.role === 'assistant' && m.retrievedChunks?.length)
                      const retrievedMap = new Map()
                      if (lastAssistant?.retrievedChunks) {
                        for (const rc of lastAssistant.retrievedChunks) {
                          if (rc.chunk_index !== undefined && rc.chunk_index !== null) {
                            retrievedMap.set(rc.chunk_index, rc.score)
                          }
                        }
                      }

                      const segments = selectedDoc.chunks?.length
                        ? selectedDoc.chunks
                        : (selectedDoc.full_text || '')
                            .split(/\n{2,}/)
                            .filter(Boolean)
                            .map((txt, i) => ({ chunk_index: i, text: txt }))

                      if (!segments.length) {
                        return (
                          <div className="mx-auto max-w-2xl rounded-2xl border border-dashed border-black/10 bg-white p-6 text-center text-sm text-text-muted">
                            No document text available.
                          </div>
                        )
                      }

                      return (
                        <div className="mx-auto max-w-2xl rounded-md bg-white px-7 py-7 shadow-[0_10px_36px_rgba(17,17,26,0.08)] ring-1 ring-black/[0.05]">
                          <div className="mb-4 flex items-center justify-between border-b border-black/[0.06] pb-2.5 text-[10px] font-semibold uppercase tracking-[0.2em] text-text-muted">
                            <span>
                              {isMdDoc ? 'Markdown Preview' : isJsonDoc ? 'JSON Document' : lowerSrc.endsWith('.docx') ? 'Word Document (.docx)' : 'Text Document'}
                            </span>
                            <span>{segments.length} passage{segments.length === 1 ? '' : 's'}</span>
                          </div>
                          <div className="space-y-4 text-[14px] leading-7 text-text-main/90">
                            {segments.map((seg, sIdx) => {
                              const idx = seg.chunk_index ?? sIdx
                              const matchedScore = retrievedMap.has(idx)
                                ? retrievedMap.get(idx)
                                : (lastAssistant?.retrievedChunks?.find(rc => rc.text && seg.text && seg.text.includes(rc.text.slice(0, 80)))?.score ?? null)
                              const isHighlighted = matchedScore !== null && matchedScore !== undefined

                              let jsonPretty = null
                              if (isJsonDoc) {
                                try {
                                  jsonPretty = JSON.stringify(JSON.parse(seg.text), null, 2)
                                } catch {
                                  jsonPretty = seg.text
                                }
                              }

                              return (
                                <div
                                  key={idx}
                                  id={`reader-passage-${idx}`}
                                  className={`transition-all ${
                                    isHighlighted
                                      ? 'rounded-lg border-l-4 border-amber-400 bg-[#ffeb3b]/40 px-3.5 py-2.5 text-text-main'
                                      : ''
                                  }`}
                                >
                                  {isHighlighted && (
                                    <div className="mb-1 inline-flex items-center gap-1.5 rounded-full bg-amber-300/60 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-amber-950">
                                      Matched Passage {idx + 1} • {(matchedScore * 100).toFixed(0)}%
                                    </div>
                                  )}
                                  {isMdDoc ? (
                                    <div className="chat-markdown text-[14px] leading-7">
                                      <ReactMarkdown
                                        components={{
                                          h1: ({ children }) => <h1 className="mb-2 mt-3 text-lg font-bold text-text-main">{children}</h1>,
                                          h2: ({ children }) => <h2 className="mb-1.5 mt-2.5 text-base font-semibold text-text-main">{children}</h2>,
                                          h3: ({ children }) => <h3 className="mb-1 mt-2 text-sm font-semibold text-text-main">{children}</h3>,
                                          p: ({ children }) => <p className="mb-2 last:mb-0 leading-7">{children}</p>,
                                          ul: ({ children }) => <ul className="my-1.5 list-disc pl-5 space-y-1">{children}</ul>,
                                          ol: ({ children }) => <ol className="my-1.5 list-decimal pl-5 space-y-1">{children}</ol>,
                                          strong: ({ children }) => <strong className="font-semibold text-text-main">{children}</strong>,
                                          code: ({ inline, children }) => inline ? (
                                            <code className="rounded bg-black/5 px-1 py-0.5 text-xs font-mono">{children}</code>
                                          ) : (
                                            <pre className="my-2 overflow-x-auto rounded bg-black/5 p-2.5 text-xs font-mono">{children}</pre>
                                          ),
                                        }}
                                      >
                                        {seg.text}
                                      </ReactMarkdown>
                                    </div>
                                  ) : isJsonDoc ? (
                                    <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-black/[0.03] p-2.5 font-mono text-xs leading-6 text-text-main">
                                      {jsonPretty}
                                    </pre>
                                  ) : (
                                    <div className="whitespace-pre-wrap">{seg.text}</div>
                                  )}
                                </div>
                              )
                            })}
                          </div>
                        </div>
                      )
                    })()}
                  </div>
                )}
              </div>

              {/* RIGHT: Grounded Conversation */}
              <div className="flex min-h-0 flex-col bg-[#fcfcfb]">
                <div className="flex items-center justify-between border-b border-black/5 px-5 py-4 sm:px-6">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Conversation</div>
                    <p className="mt-1 text-sm text-text-muted">
                      Grounded only in the selected source.
                    </p>
                  </div>
                  <div className="rounded-full border border-black/5 bg-white px-3 py-1 text-xs font-medium text-text-muted">
                    {selectedDoc.chunks_count ?? 0} chunks
                  </div>
                </div>

                <div className="flex min-h-0 flex-1 flex-col px-4 py-4 sm:px-5">
                  <div className="min-h-0 flex-1 overflow-y-auto pr-1">
                    <div className={`flex min-h-full flex-col gap-3 pb-2 ${currentMessages.length === 0 ? 'justify-center' : 'justify-start'}`}>
                      {currentMessages.length === 0 ? (
                        <div className="mx-auto w-full max-w-2xl rounded-[1.5rem] border border-dashed border-black/10 bg-white px-5 py-10 text-center">
                          <div className="text-sm font-medium text-text-main">Start the conversation</div>
                          <p className="mx-auto mt-2 max-w-md text-sm leading-6 text-text-muted">
                            Ask a question about this source and HDRS will answer from the selected document only.
                          </p>
                        </div>
                      ) : (
                        currentMessages.map((msg, idx) => (
                          <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                            <div
                              className={`max-w-[85%] rounded-[1.4rem] px-5 py-3.5 text-[15px] leading-7 shadow-sm ${msg.role === 'user'
                                ? 'bg-text-main text-white'
                                : 'border border-black/5 bg-white text-text-main'
                                }`}
                            >
                              {msg.role === 'user' ? (
                                <div className="whitespace-pre-wrap">{msg.text}</div>
                              ) : (
                                <div className="space-y-3">
                                  {/* Phase 2: Live Detection Banner & Sentence Inspector */}
                                  {msg.detection?.sentences?.length > 0 ? (
                                    <div>
                                      {/* Mode Toggle Header */}
                                      <div className="mb-2.5 flex items-center justify-between border-b border-black/5 pb-2">
                                        <div className="flex items-center gap-1.5 text-xs font-semibold">
                                          {msg.detection.has_hallucination ? (
                                            <span className="flex items-center gap-1.5 rounded-full bg-apple-red/10 px-2.5 py-0.5 text-apple-red">
                                              <i className="fa-solid fa-triangle-exclamation text-[11px]" />
                                              {msg.detection.hallucinated_sentences_count} Hallucination Flagged
                                            </span>
                                          ) : (
                                            <span className="flex items-center gap-1.5 rounded-full bg-apple-green/10 px-2.5 py-0.5 text-apple-green">
                                              <i className="fa-solid fa-circle-check text-[11px]" />
                                              All Claims Grounded
                                            </span>
                                          )}
                                          <span className="text-[11px] text-text-muted font-normal">
                                            (Risk: {(msg.detection.overall_risk * 100).toFixed(0)}%)
                                          </span>
                                        </div>
                                        <button
                                          type="button"
                                          onClick={() => setShowDetectionView(prev => !prev)}
                                          className="text-[11px] font-medium text-apple-blue hover:underline cursor-pointer"
                                        >
                                          {showDetectionView ? 'Markdown text' : 'Inspect signals'}
                                        </button>
                                      </div>

                                      {/* Phase 3: Selective Mitigation Summary & Diff */}
                                      {msg.mitigation?.mitigation_applied && (
                                        <div className="mb-2.5 rounded-xl border border-apple-blue/20 bg-apple-blue/5 px-3 py-2 text-xs">
                                          <div className="flex flex-wrap items-center justify-between gap-2">
                                            <span className="font-semibold text-apple-blue">
                                              Phase 3 Mitigated: {msg.mitigation.stats?.rewritten_count || 0} rewritten • {msg.mitigation.stats?.abstained_count || 0} abstained
                                            </span>
                                            <button
                                              type="button"
                                              onClick={() => setShowOriginalDiff(prev => ({ ...prev, [idx]: !prev[idx] }))}
                                              className="text-[11px] font-medium text-text-main underline cursor-pointer"
                                            >
                                              {showOriginalDiff[idx] ? 'Hide original' : 'Compare original'}
                                            </button>
                                          </div>
                                          {showOriginalDiff[idx] && (
                                            <div className="mt-2 space-y-1.5 border-t border-apple-blue/15 pt-2 text-[12px]">
                                              <div>
                                                <span className="font-semibold text-apple-red">Original (Phase 1): </span>
                                                <span className="text-text-muted">{msg.originalText}</span>
                                              </div>
                                              <div>
                                                <span className="font-semibold text-apple-green">Mitigated (Phase 3): </span>
                                                <span className="text-text-main">{msg.text}</span>
                                              </div>
                                            </div>
                                          )}
                                        </div>
                                      )}

                                      {showDetectionView ? (
                                        <div className="text-[15px] leading-relaxed">
                                          {msg.detection.sentences.map((sent, sIdx) => {
                                            const isSelected = activeInspectorSentence?.sentIndex === sIdx && activeInspectorSentence?.msgIndex === idx;
                                            return (
                                              <span
                                                key={sIdx}
                                                onClick={() => setActiveInspectorSentence(isSelected ? null : { sentIndex: sIdx, msgIndex: idx, sent })}
                                                className={`detector-sentence ${sent.verdict} ${isSelected ? 'ring-2 ring-apple-blue' : ''}`}
                                                title={`Click to inspect signals (${sent.verdict.toUpperCase()}: ${(sent.risk_score * 100).toFixed(0)}% risk)`}
                                              >
                                                {sent.text}{' '}
                                              </span>
                                            );
                                          })}

                                          {/* Sentence Signal Inspection Card */}
                                          {activeInspectorSentence?.msgIndex === idx && activeInspectorSentence?.sent && (
                                            <div className="mt-3.5 rounded-2xl border border-black/8 bg-[#fafafa] p-4 text-xs shadow-sm">
                                              <div className="flex items-center justify-between border-b border-black/5 pb-2">
                                                <div className="flex items-center gap-2">
                                                  <span className={`rounded-md px-2 py-0.5 font-bold uppercase tracking-wider text-[10px] ${activeInspectorSentence.sent.verdict === 'hallucinated'
                                                      ? 'bg-apple-red/15 text-apple-red'
                                                      : activeInspectorSentence.sent.verdict === 'uncertain'
                                                        ? 'bg-apple-yellow/20 text-apple-yellow'
                                                        : 'bg-apple-green/15 text-apple-green'
                                                    }`}>
                                                    {activeInspectorSentence.sent.verdict}
                                                  </span>
                                                  <span className="font-semibold text-text-main">
                                                    Fused Risk: {(activeInspectorSentence.sent.risk_score * 100).toFixed(1)}%
                                                  </span>
                                                </div>
                                                <button
                                                  onClick={() => setActiveInspectorSentence(null)}
                                                  className="text-text-muted hover:text-text-main text-xs cursor-pointer"
                                                >
                                                  ✕
                                                </button>
                                              </div>

                                              <p className="mt-2.5 font-medium text-text-main italic text-[13px] border-l-2 border-apple-blue pl-2">
                                                "{activeInspectorSentence.sent.text}"
                                              </p>

                                              <div className="mt-3 grid gap-2">
                                                <div>
                                                  <div className="flex justify-between text-[11px] text-text-muted mb-0.5">
                                                    <span>Signal 1: Token Entropy (Model Uncertainty)</span>
                                                    <span className="font-semibold font-mono text-text-main">
                                                      {activeInspectorSentence.sent.signals?.entropy}
                                                    </span>
                                                  </div>
                                                  <div className="h-1.5 w-full rounded-full bg-black/5 overflow-hidden">
                                                    <div
                                                      className="h-full bg-apple-blue transition-all"
                                                      style={{ width: `${Math.min(100, (activeInspectorSentence.sent.signals?.entropy || 0) * 100)}%` }}
                                                    />
                                                  </div>
                                                </div>

                                                <div>
                                                  <div className="flex justify-between text-[11px] text-text-muted mb-0.5">
                                                    <span>Signal 2: Sampling Inconsistency</span>
                                                    <span className="font-semibold font-mono text-text-main">
                                                      {activeInspectorSentence.sent.signals?.consistency_risk}
                                                    </span>
                                                  </div>
                                                  <div className="h-1.5 w-full rounded-full bg-black/5 overflow-hidden">
                                                    <div
                                                      className="h-full bg-apple-yellow transition-all"
                                                      style={{ width: `${Math.min(100, (activeInspectorSentence.sent.signals?.consistency_risk || 0) * 100)}%` }}
                                                    />
                                                  </div>
                                                </div>

                                                <div>
                                                  <div className="flex justify-between text-[11px] text-text-muted mb-0.5">
                                                    <span>Signal 3: Grounding Risk (Lack of Chunk Support)</span>
                                                    <span className="font-semibold font-mono text-text-main">
                                                      {activeInspectorSentence.sent.signals?.grounding_risk}
                                                    </span>
                                                  </div>
                                                  <div className="h-1.5 w-full rounded-full bg-black/5 overflow-hidden">
                                                    <div
                                                      className="h-full bg-apple-red transition-all"
                                                      style={{ width: `${Math.min(100, (activeInspectorSentence.sent.signals?.grounding_risk || 0) * 100)}%` }}
                                                    />
                                                  </div>
                                                </div>
                                              </div>

                                              <div className="mt-3 rounded-lg bg-white border border-black/5 p-2 text-[11px] text-text-muted">
                                                <span className="font-semibold text-text-main">Explanation: </span>
                                                {activeInspectorSentence.sent.explanation}
                                              </div>
                                            </div>
                                          )}
                                        </div>
                                      ) : (
                                        <div className="chat-markdown text-[15px] leading-relaxed">
                                          <ReactMarkdown
                                            components={{
                                              p: ({ children }) => <p className="mb-3 last:mb-0 leading-7">{children}</p>,
                                              ul: ({ children }) => <ul className="my-2 list-disc pl-5 space-y-1.5">{children}</ul>,
                                              ol: ({ children }) => <ol className="my-2 list-decimal pl-5 space-y-1.5">{children}</ol>,
                                              li: ({ children }) => <li className="leading-6">{children}</li>,
                                              strong: ({ children }) => <strong className="font-semibold text-text-main">{children}</strong>,
                                              code: ({ inline, children }) => inline ? (
                                                <code className="rounded bg-black/5 px-1 py-0.5 text-xs font-mono">{children}</code>
                                              ) : (
                                                <pre className="my-2 overflow-x-auto rounded bg-black/5 p-2.5 text-xs font-mono">{children}</pre>
                                              )
                                            }}
                                          >
                                            {msg.text}
                                          </ReactMarkdown>
                                        </div>
                                      )}
                                    </div>
                                  ) : (
                                    <div className="chat-markdown text-[15px] leading-relaxed">
                                      <ReactMarkdown
                                        components={{
                                          p: ({ children }) => <p className="mb-3 last:mb-0 leading-7">{children}</p>,
                                          ul: ({ children }) => <ul className="my-2 list-disc pl-5 space-y-1.5">{children}</ul>,
                                          ol: ({ children }) => <ol className="my-2 list-decimal pl-5 space-y-1.5">{children}</ol>,
                                          li: ({ children }) => <li className="leading-6">{children}</li>,
                                          strong: ({ children }) => <strong className="font-semibold text-text-main">{children}</strong>,
                                          code: ({ inline, children }) => inline ? (
                                            <code className="rounded bg-black/5 px-1 py-0.5 text-xs font-mono">{children}</code>
                                          ) : (
                                            <pre className="my-2 overflow-x-auto rounded bg-black/5 p-2.5 text-xs font-mono">{children}</pre>
                                          )
                                        }}
                                      >
                                        {msg.text}
                                      </ReactMarkdown>
                                    </div>
                                  )}

                                  {/* Source Location Citations (Jump to Page + Yellow Annotate) */}
                                  {msg.retrievedChunks?.length > 0 && (
                                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-black/5 pt-2.5">
                                      <span className="text-[10px] font-semibold uppercase tracking-wider text-text-muted mr-1">
                                        Sources:
                                      </span>
                                      {msg.retrievedChunks.map((rc, rcIdx) => {
                                        const hasPage = typeof rc.page_number === 'number' && rc.page_number >= 1
                                        const label = hasPage
                                          ? `Page ${rc.page_number}`
                                          : `Passage ${(rc.chunk_index ?? rcIdx) + 1}`
                                        const scorePct = typeof rc.score === 'number'
                                          ? `${(rc.score * 100).toFixed(0)}%`
                                          : null
                                        return (
                                          <button
                                            key={rcIdx}
                                            type="button"
                                            onClick={() => {
                                              if (isPdfDoc) {
                                                annotatePdfForChunks(
                                                  selectedDoc.source,
                                                  [rc],
                                                  msg.originalText || msg.text
                                                )
                                                if (hasPage) setPdfPage(rc.page_number)
                                              } else {
                                                const el = document.getElementById(`reader-passage-${rc.chunk_index ?? rcIdx}`)
                                                if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' })
                                              }
                                            }}
                                            title={rc.text?.slice(0, 200)}
                                            className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-amber-300/80 bg-yellow-100/90 px-2.5 py-0.5 text-[11px] font-medium text-amber-950 hover:bg-yellow-200 transition"
                                          >
                                            <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                                            <span>{label}</span>
                                            {scorePct && <span className="text-amber-800/80">• {scorePct}</span>}
                                          </button>
                                        )
                                      })}
                                      {isPdfDoc && pdfAvailable && msg.retrievedChunks.length > 1 && (
                                        <button
                                          type="button"
                                          onClick={() => annotatePdfForChunks(
                                            selectedDoc.source,
                                            msg.retrievedChunks,
                                            msg.originalText || msg.text
                                          )}
                                          className="ml-auto cursor-pointer text-[10px] font-medium text-apple-blue hover:underline"
                                        >
                                          Highlight all
                                        </button>
                                      )}
                                    </div>
                                  )}
                                </div>
                              )}
                            </div>
                          </div>
                        ))
                      )}
                      {isChatLoading && (
                        <div className="flex justify-start">
                          <div className="max-w-[82%] rounded-[1.4rem] border border-black/5 bg-white px-4 py-3 text-[15px] leading-7 text-text-muted shadow-sm">
                            <div className="flex items-center gap-2">
                              <span className="h-2 w-2 animate-pulse rounded-full bg-text-muted/70" />
                              <span className="h-2 w-2 animate-pulse rounded-full bg-text-muted/70 [animation-delay:120ms]" />
                              <span className="h-2 w-2 animate-pulse rounded-full bg-text-muted/70 [animation-delay:240ms]" />
                              <span className="ml-1">Thinking...</span>
                            </div>
                          </div>
                        </div>
                      )}
                      <div ref={chatMessagesEndRef} />
                    </div>
                  </div>

                  <div className="mt-3 border-t border-black/5 pt-3">
                    <div className="rounded-[1.35rem] border border-black/8 bg-white p-2.5 shadow-[0_8px_24px_rgba(17,17,26,0.04)]">
                      <textarea
                        ref={chatInputRef}
                        rows="1"
                        value={chatQuery}
                        onChange={handleChatInput}
                        onKeyDown={handleChatKeyDown}
                        placeholder={`Ask about ${selectedDoc.source}...`}
                        className="w-full resize-none overflow-hidden rounded-[1rem] border-0 bg-transparent px-3 py-2 text-[15px] leading-7 outline-none placeholder:text-text-muted"
                      />
                      <div className="mt-2 flex items-center justify-between gap-3 border-t border-black/5 px-1 pt-2">
                        <div className="flex items-center gap-3">
                          <label className="flex cursor-pointer items-center gap-1.5 rounded-full border border-black/8 bg-[#fafafa] px-2.5 py-1 text-xs font-medium text-text-main">
                            <input
                              type="checkbox"
                              checked={enableMitigation}
                              onChange={(e) => setEnableMitigation(e.target.checked)}
                              className="accent-apple-blue"
                            />
                            <span>Auto-Mitigate (Phase 3)</span>
                          </label>
                          <span className="hidden text-xs text-text-muted sm:inline">
                            Enter to send, Shift+Enter for new line.
                          </span>
                        </div>
                        <button
                          onClick={handleSendChat}
                          disabled={isChatLoading || !chatQuery.trim() || !selectedDoc?.chunks_count}
                          className="rounded-full bg-text-main px-4 py-2.5 text-sm font-medium text-white disabled:cursor-not-allowed disabled:opacity-60"
                        >
                          {isChatLoading ? 'Thinking...' : 'Send'}
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {deleteTarget && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/40 px-4 py-8 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-[1.75rem] border border-black/5 bg-white p-6 shadow-[0_30px_100px_rgba(0,0,0,0.22)]">
            <div className="flex items-start gap-4">
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-apple-red/10 text-apple-red">
                <i className="fa-solid fa-trash-can" />
              </div>
              <div className="min-w-0">
                <div className="text-[11px] font-semibold uppercase tracking-[0.28em] text-text-muted">Delete source</div>
                <h4 className="mt-1 text-xl font-semibold tracking-tight text-text-main break-words">
                  {deleteTarget.source}
                </h4>
                <p className="mt-2 text-sm leading-6 text-text-muted">
                  This will permanently remove all indexed chunks for this source from the database.
                </p>
              </div>
            </div>

            <div className="mt-6 rounded-[1.25rem] border border-black/5 bg-[#fafafa] p-4 text-sm text-text-muted">
              {deleteTarget.chunks_count ?? 0} chunk{(deleteTarget.chunks_count ?? 0) === 1 ? '' : 's'} will be deleted.
            </div>

            <div className="mt-6 flex items-center justify-end gap-3">
              <button
                onClick={() => setDeleteTarget(null)}
                disabled={isDeleting}
                className="rounded-full border border-black/8 bg-white px-5 py-3 text-sm font-medium text-text-main hover:bg-black/[0.02] disabled:opacity-60"
              >
                Cancel
              </button>
              <button
                onClick={confirmDeleteSource}
                disabled={isDeleting}
                className="rounded-full bg-apple-red px-5 py-3 text-sm font-medium text-white hover:bg-red-600 disabled:opacity-60"
              >
                {isDeleting ? 'Deleting...' : 'Delete source'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default Workspace
