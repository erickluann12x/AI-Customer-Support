export class SupportError extends Error {}

export const invalidMessage = 'Digite uma mensagem de até 2.000 caracteres.'

export async function sendSupportMessage(message: string): Promise<string> {
  const result = await fetch('/support/message', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  })

  if (result.status === 422) {
    throw new SupportError(invalidMessage)
  }
  if (result.status === 503) {
    throw new SupportError('O atendimento está temporariamente indisponível. Tente novamente em instantes.')
  }
  if (!result.ok) {
    throw new Error()
  }

  const body = await result.json() as { response?: unknown }
  if (typeof body.response !== 'string' || !body.response.trim()) {
    throw new Error()
  }
  return body.response
}
