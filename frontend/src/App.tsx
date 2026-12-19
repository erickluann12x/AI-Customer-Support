import { useRef, useState } from 'react'
import { invalidMessage, sendSupportMessage, SupportError } from './api/support'
import { Composer, Transcript } from './components/Conversation'
import type { Message } from './components/Conversation'
import { Sidebar } from './components/Sidebar'

type Conversation = {
  id: number
  messages: Message[]
  draft: string
  pending: boolean
  error: string
}

function createConversation(id: number): Conversation {
  return { id, messages: [], draft: '', pending: false, error: '' }
}

export default function App() {
  const [conversations, setConversations] = useState(() => [createConversation(0)])
  const [activeId, setActiveId] = useState(0)
  const nextId = useRef(1)
  const inFlight = useRef(new Set<number>())
  const active = conversations.find(({ id }) => id === activeId)!

  function update(id: number, changes: Partial<Omit<Conversation, 'id'>>) {
    setConversations((current) => current.map((item) => item.id === id ? { ...item, ...changes } : item))
  }

  function startConversation() {
    if (!active.messages.length && !active.draft && !active.pending) return
    const id = nextId.current++
    setConversations((current) => [createConversation(id), ...current.filter(
      (item) => item.messages.length || item.pending || item.draft.trim(),
    )])
    setActiveId(id)
  }

  async function send() {
    const text = active.draft.trim()
    if (!text || active.pending || inFlight.current.has(activeId)) return
    if (Array.from(text).length > 2000) {
      update(activeId, { error: invalidMessage })
      return
    }

    // Bloqueia outro submit mesmo antes de o React renderizar o estado pendente.
    inFlight.current.add(activeId)
    const userMessage: Message = { id: nextId.current++, author: 'user', text, sentAt: new Date() }
    update(activeId, { error: '', pending: true, messages: [...active.messages, userMessage] })

    try {
      const response = await sendSupportMessage(text)
      const reply: Message = { id: nextId.current++, author: 'relay', text: response, sentAt: new Date() }
      update(activeId, { draft: '', pending: false, messages: [...active.messages, userMessage, reply] })
    } catch (error) {
      update(activeId, {
        pending: false,
        messages: active.messages,
        error: error instanceof SupportError
          ? error.message
          : 'Não foi possível enviar a mensagem. Tente novamente.',
      })
    } finally {
      inFlight.current.delete(activeId)
    }
  }

  const history = conversations.flatMap(({ id, messages, draft }) => {
    const title = messages[0]?.text || draft.trim()
    return title && (messages.length || id !== activeId) ? [{ id, title }] : []
  })

  return (
    <div className="workspace">
      <Sidebar conversations={history} activeId={activeId} onSelect={setActiveId} onNew={startConversation} />
      <main className="main">
        <header className="topbar">
          <p className="flex items-center gap-3"><span className="text-muted">Atendimento</span><span aria-hidden="true">/</span><strong>Rastreamento de pedidos</strong></p>
          <span className="assistant-label">Assistente de IA</span>
        </header>
        <div className="conversation">
          <section className="transcript" aria-label="Histórico de mensagens" tabIndex={0}>
            <header className="intro">
              <p className="metadata">Suporte a pedidos</p>
              <h1>Acompanhe seu pedido</h1>
              <p className="text-muted">Tire dúvidas sobre entregas, pagamentos ou próximos passos.</p>
            </header>
            <Transcript key={activeId} messages={active.messages} pending={active.pending} />
          </section>
          <Composer
            key={activeId}
            draft={active.draft}
            error={active.error}
            pending={active.pending}
            showSuggestions={!active.messages.length}
            onDraft={(draft) => update(activeId, { draft, error: '' })}
            onSend={send}
          />
        </div>
      </main>
    </div>
  )
}
