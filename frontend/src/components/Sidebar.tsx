import { RelayMark } from './Conversation'

type SidebarProps = {
  conversations: { id: number; title: string }[]
  activeId: number
  onSelect: (id: number) => void
  onNew: () => void
}

export function Sidebar({ conversations, activeId, onSelect, onNew }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="brand"><RelayMark /> Relay</div>
      <button className="primary new-conversation" type="button" onClick={onNew}>
        <span aria-hidden="true">+</span> Nova conversa
      </button>
      <nav className="history" aria-label="Conversas">
        <p className="metadata mb-3">Conversas</p>
        {conversations.length === 0 && <p className="text-sm text-muted">Nenhuma conversa nesta sessão.</p>}
        <ul className="space-y-1">
          {conversations.map(({ id, title }) => (
            <li key={id}>
              <button
                type="button"
                className="conversation-link"
                aria-current={id === activeId ? 'true' : undefined}
                onClick={() => onSelect(id)}
              >
                <span className="chat-icon" aria-hidden="true" />
                <span className="truncate">{title}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  )
}
