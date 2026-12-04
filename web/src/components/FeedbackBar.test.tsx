import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { Message } from '../lib/types'
import FeedbackBar from './FeedbackBar'

const msg: Message = { id: 'a1', role: 'assistant', content: 'x', grounded: true, traceId: 't1' }

function setup(message: Message = msg) {
  const onSubmit = vi.fn()
  const onReask = vi.fn()
  const onPrefill = vi.fn()
  render(
    <FeedbackBar message={message} originalQuestion="What is the rate?" onSubmit={onSubmit} onReask={onReask} onPrefill={onPrefill} />,
  )
  return { onSubmit, onReask, onPrefill }
}

describe('FeedbackBar', () => {
  it('👍 submits value 1 and marks the message', async () => {
    const { onSubmit } = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Helpful' }))
    expect(onSubmit).toHaveBeenCalledWith(1, undefined, undefined)
  })

  it('shows the selection from the saved feedback', () => {
    setup({ ...msg, feedback: { value: 1 } })
    expect(screen.getByRole('button', { name: 'Helpful' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('👎 shows the four reason chips', async () => {
    setup()
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    for (const n of ['Wrong loan program', 'Missing detail', 'Not what I asked', 'Other…'])
      expect(screen.getByRole('button', { name: n })).toBeInTheDocument()
  })

  it("Wrong loan program → program chips → re-asks '<q> (for 7(a) Express)'", async () => {
    const { onSubmit, onReask } = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await userEvent.click(screen.getByRole('button', { name: 'Wrong loan program' }))
    expect(onSubmit).toHaveBeenCalledWith(-1, 'wrong_program', undefined)
    for (const n of ['Standard 7(a)', '7(a) Express', '7(a) Working Capital Pilot', '504'])
      expect(screen.getByRole('button', { name: n })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: '7(a) Express' }))
    expect(onReask).toHaveBeenCalledWith('What is the rate? (for 7(a) Express)')
  })

  it('Missing detail prefills the composer with the original question', async () => {
    const { onSubmit, onPrefill } = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await userEvent.click(screen.getByRole('button', { name: 'Missing detail' }))
    expect(onSubmit).toHaveBeenCalledWith(-1, 'missing_detail', undefined)
    expect(onPrefill).toHaveBeenCalledWith('What is the rate?')
  })

  it('Other limits the comment to 300 characters and submits on Send', async () => {
    const { onSubmit } = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await userEvent.click(screen.getByRole('button', { name: 'Other…' }))
    expect(onSubmit).not.toHaveBeenCalled()
    const box = screen.getByRole('textbox', { name: 'Comment' })
    await userEvent.click(box)
    await userEvent.paste('a'.repeat(400))
    expect(box).toHaveValue('a'.repeat(300))
    await userEvent.click(screen.getByRole('button', { name: 'Send feedback' }))
    expect(onSubmit).toHaveBeenCalledWith(-1, 'other', 'a'.repeat(300))
  })

  it('hides feedback when the message has no traceId', () => {
    setup({ ...msg, traceId: undefined })
    expect(screen.queryByRole('button', { name: 'Helpful' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Not helpful' })).not.toBeInTheDocument()
  })

  it('does not duplicate submissions on repeat clicks', async () => {
    const { onSubmit, onPrefill } = setup()
    await userEvent.dblClick(screen.getByRole('button', { name: 'Helpful' }))
    expect(onSubmit).toHaveBeenCalledTimes(1)
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await userEvent.click(screen.getByRole('button', { name: 'Missing detail' }))
    await userEvent.click(screen.getByRole('button', { name: 'Missing detail' }))
    expect(onSubmit).toHaveBeenCalledTimes(2)
    expect(onPrefill).toHaveBeenCalledTimes(1)
    await userEvent.click(screen.getByRole('button', { name: 'Other…' }))
    await userEvent.type(screen.getByRole('textbox', { name: 'Comment' }), 'hi')
    await userEvent.click(screen.getByRole('button', { name: 'Send feedback' }))
    await userEvent.click(screen.getByRole('button', { name: 'Send feedback' }))
    expect(onSubmit).toHaveBeenCalledTimes(3)
  })
})
