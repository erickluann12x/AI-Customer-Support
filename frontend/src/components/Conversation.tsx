import { useEffect, useRef } from 'react'
import type { FormEvent } from 'react'

export type Message = {
  id: number
  author: 'user' | 'relay'
  text: string
  sentAt: Date
}

const timeFormat = new Intl.DateTimeFormat('pt-BR', { hour: '2-digit', minute: '2-digit' })
const dateFormat = new Intl.DateTimeFormat('pt-BR', { dateStyle: 'full' })

export function RelayMark() {
  return <span className="relay-mark" aria-hidden="true" />
}

export function Transcript({ messages, pending }: { messages: Message[]; pending: boolean }) {
  const end = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const transcript = end.current?.closest('.transcript')
    if (transcript && (messages.length || pending)) {
      transcript.scrollTop = transcript.scrollHeight
    } else if (transcript) {
      transcript.scrollTop = 0
    }
  }, [messages.length, pending])

  return (
    <div role="log" aria-label="Mensagens da conversa" className="space-y-4">
      {messages.map((message, index) => {
        const date = dateFormat.format(message.sentAt)
        const previous = messages[index - 1]
        const newDay = !previous || dateFormat.format(previous.sentAt) !== date
        const isUser = message.author === 'user'

        return (
          <div key={message.id}>
            {newDay && <p className="date-divider">{date}</p>}
            <article className={isUser ? 'message message-user' : 'message'}>
              <header className="flex items-center gap-2">
                {!isUser && <RelayMark />}
                <strong>{isUser ? 'Você' : 'Assistente Relay'}</strong>
                <time dateTime={message.sentAt.toISOString()}>{timeFormat.format(message.sentAt)}</time>
              </header>
              <p>{message.text}</p>
            </article>
          </div>
        )
      })}
      <div ref={end} />
    </div>
  )
}

const suggestions = [
  'Como rastreio meu pedido?',
  'E se a entrega atrasar?',
  'Como funciona a devolução?',
]

type ComposerProps = {
  draft: string
  error: string
  pending: boolean
  showSuggestions: boolean
  onDraft: (value: string) => void
  onSend: () => void
}

export function Composer({ draft, error, pending, showSuggestions, onDraft, onSend }: ComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null)

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending || !draft.trim()) return
    input.current?.focus()
    onSend()
  }

  return (
    <div className="composer">
      {showSuggestions && (
        <div className="suggestions" aria-label="Sugestões de perguntas" role="group">
          {suggestions.map((suggestion) => (
            <button key={suggestion} type="button" className="suggestion" onClick={() => {
              onDraft(suggestion)
              input.current?.focus()
            }}>
              {suggestion}
            </button>
          ))}
        </div>
      )}
      <p role="status" className="sr-only">{pending ? 'O assistente Relay está respondendo.' : ''}</p>
      {error && <p id="support-error" role="alert" className="mb-3 text-sm">{error}</p>}
      <form onSubmit={submit} className="composer-form">
        <label htmlFor="support-message" className="sr-only">Sua mensagem</label>
        <textarea
          ref={input}
          id="support-message"
          rows={1}
          value={draft}
          readOnly={pending}
          aria-describedby={error ? 'support-error' : undefined}
          placeholder="Digite sua mensagem…"
          onChange={(event) => onDraft(event.target.value)}
        />
        <button className="primary" disabled={pending || !draft.trim()} type="submit">
          <span aria-hidden="true">↑</span> {pending ? 'Enviando' : 'Enviar'}
        </button>
      </form>
      <p className="mt-2 text-center text-xs text-muted">O Relay pode cometer erros. Confira informações importantes.</p>
    </div>
  )
}
