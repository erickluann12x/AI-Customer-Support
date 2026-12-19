import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import App from './App'

const request = vi.fn<typeof fetch>()
const draft = '  Onde está meu pedido?  '
const reply = 'Seu pedido está em trânsito.'
const log = () => within(screen.getByRole('log'))
const sendButton = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Enviar' })

function typeMessage(value: string) {
  const input = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Sua mensagem' })
  fireEvent.change(input, { target: { value } })
  return input
}

beforeEach(() => {
  vi.stubGlobal('fetch', request)
  render(<App />)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  request.mockReset()
})

it('envia uma única vez e limpa o rascunho ao receber a resposta', async () => {
  let resolve!: (value: Response) => void
  request.mockReturnValueOnce(new Promise((done) => { resolve = done }))
  const input = typeMessage(draft)
  act(() => {
    fireEvent.submit(input.form!)
    fireEvent.submit(input.form!)
  })
  expect(input.readOnly).toBe(true)
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Enviando' }).disabled).toBe(true)
  expect(screen.getByRole('status').textContent).toContain('respondendo')
  expect(log().getByText(draft.trim())).toBeTruthy()
  fireEvent.submit(input.form!)
  expect(request).toHaveBeenCalledTimes(1)
  expect(request).toHaveBeenCalledWith('/support/message', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: draft.trim() }),
  })

  resolve(Response.json({ response: reply }))
  await log().findByText(reply)
  expect(log().getAllByRole('article')).toHaveLength(2)
  expect(input.value).toBe('')
  expect(input.readOnly).toBe(false)
  expect(sendButton().disabled).toBe(true)
  expect(screen.getByRole('status').textContent).toBe('')
})

it.each([
  [422, 'Digite uma mensagem de até 2.000 caracteres.'],
  [503, 'O atendimento está temporariamente indisponível. Tente novamente em instantes.'],
  ['rede', 'Não foi possível enviar a mensagem. Tente novamente.'],
] as const)('preserva o texto após falha (%s) e permite reenviar', async (status, message) => {
  if (status === 'rede') request.mockRejectedValueOnce(new TypeError('offline'))
  else request.mockResolvedValueOnce(new Response(null, { status }))
  request.mockResolvedValueOnce(Response.json({ response: reply }))
  const input = typeMessage(draft)
  fireEvent.click(sendButton())
  expect((await screen.findByRole('alert')).textContent).toBe(message)
  expect(input.value).toBe(draft)
  expect(input.readOnly).toBe(false)
  expect(log().queryAllByRole('article')).toHaveLength(0)
  expect(request).toHaveBeenCalledTimes(1)

  fireEvent.click(sendButton())
  expect(screen.queryByRole('alert')).toBeNull()
  await log().findByText(reply)
  expect(request).toHaveBeenCalledTimes(2)
  expect(request.mock.calls[1]).toEqual(request.mock.calls[0])
  expect(log().getAllByRole('article')).toHaveLength(2)
  expect(input.value).toBe('')
})

it('mantém a falha e o rascunho na conversa de origem sem perder o histórico', async () => {
  request.mockResolvedValueOnce(Response.json({ response: reply }))
  typeMessage(draft)
  fireEvent.click(sendButton())
  await log().findByText(reply)

  let fail!: () => void
  request.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new TypeError('offline')) }))
  typeMessage('Qual o prazo?')
  fireEvent.click(sendButton())
  fireEvent.click(screen.getByRole('button', { name: 'Nova conversa' }))
  const other = typeMessage('Outro pedido')
  await act(async () => fail())
  expect(screen.queryByRole('alert')).toBeNull()
  expect(other.value).toBe('Outro pedido')
  expect(sendButton().disabled).toBe(false)

  fireEvent.click(screen.getByRole('button', { name: draft.trim() }))
  expect(screen.getByRole('alert').textContent).toContain('Tente novamente')
  expect(screen.getByRole<HTMLTextAreaElement>('textbox').value).toBe('Qual o prazo?')
  expect(log().getAllByRole('article')).toHaveLength(2)
  expect(log().getByText(reply)).toBeTruthy()
})

it('bloqueia mensagens vazias ou compostas apenas de espaços', () => {
  for (const value of ['', '  \n ']) {
    const input = typeMessage(value)
    expect(sendButton().disabled).toBe(true)
    fireEvent.submit(input.form!)
  }
  expect(request).not.toHaveBeenCalled()
})

it('rejeita texto longo e aceita a correção no limite de 2.000 caracteres', async () => {
  const valid = 'a'.repeat(1999) + '📦'
  const input = typeMessage(valid + '!')
  fireEvent.click(sendButton())
  expect(request).not.toHaveBeenCalled()
  expect(screen.getByRole('alert').textContent).toContain('2.000')
  expect(input.value).toBe(valid + '!')
  typeMessage(valid)
  expect(screen.queryByRole('alert')).toBeNull()
  request.mockResolvedValueOnce(Response.json({ response: reply }))
  fireEvent.click(sendButton())
  await log().findByText(reply)
})
