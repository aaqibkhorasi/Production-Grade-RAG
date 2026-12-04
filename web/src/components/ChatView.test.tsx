import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { ERROR_MESSAGE, EXAMPLE_QUESTIONS } from '../copy'
import { fetchMeta, sendFeedback, StreamError, streamQuery, type StreamHandlers } from '../lib/api'
import { loadConversations } from '../lib/storage'

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>()
  return { ...actual, streamQuery: vi.fn(), fetchMeta: vi.fn(), sendFeedback: vi.fn() }
})

const mockStream = vi.mocked(streamQuery)
const mockMeta = vi.mocked(fetchMeta)

/** A streamQuery mock the test drives step by step. */
function controlledStream() {
  let handlers!: StreamHandlers
  let resolve!: () => void
  let reject!: (e: unknown) => void
  mockStream.mockImplementationOnce((_q, _h, h) => {
    handlers = h
    return new Promise<void>((res, rej) => {
      resolve = res
      reject = rej
    })
  })
  return {
    get handlers() {
      return handlers
    },
    resolve: () => act(async () => resolve()),
    reject: (e: unknown) => act(async () => reject(e)),
  }
}

beforeEach(() => {
  localStorage.clear()
  mockStream.mockReset()
  mockMeta.mockReset()
  vi.mocked(sendFeedback).mockReset().mockResolvedValue(undefined)
  mockMeta.mockResolvedValue({
    documents: [
      { source_doc: 'sop', title: 'SOP 50 10 8.1', effective_date: '2026-10-01', url: 'u1' },
      { source_doc: 'cfr', title: '13 CFR Part 121', effective_date: '2026-01-01', url: 'u2' },
    ],
  })
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('ChatView', () => {
  it('shows example questions on an empty chat and sends one when clicked', async () => {
    mockStream.mockResolvedValueOnce(undefined)
    render(<App />)
    expect(
      await screen.findByText(
        'Answers from 2 SBA documents: SOP 50 10 8.1 (effective 2026-10-01), 13 CFR Part 121 (effective 2026-01-01)',
      ),
    ).toBeInTheDocument()
    for (const q of EXAMPLE_QUESTIONS) {
      expect(screen.getByRole('button', { name: q })).toBeInTheDocument()
    }
    await userEvent.click(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[0] }))
    expect(mockStream).toHaveBeenCalledWith(EXAMPLE_QUESTIONS[0], [], expect.any(Object), expect.any(AbortSignal))
  })

  it('omits the scope line when /meta fails but still shows examples', async () => {
    mockMeta.mockReset()
    mockMeta.mockRejectedValueOnce(new Error('down'))
    render(<App />)
    await waitFor(() => expect(mockMeta).toHaveBeenCalled())
    expect(screen.queryByText(/Answers from/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[1] })).toBeInTheDocument()
  })

  it('shows progress labels while a request is in flight', async () => {
    const s = controlledStream()
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'What is the fee?{Enter}')
    act(() => s.handlers.onProgress('retrieve'))
    expect(screen.getByText('Searching the documents')).toBeInTheDocument()
    expect(screen.queryByText('Drafting an answer')).not.toBeInTheDocument()
    act(() => {
      s.handlers.onProgress('grounding_gate')
      s.handlers.onProgress('generate')
    })
    expect(screen.getByText('Searching the documents')).toBeInTheDocument()
    expect(screen.getByText('Drafting an answer')).toBeInTheDocument()
    expect(screen.queryByText(/grounding_gate/)).not.toBeInTheDocument()
    act(() => {
      s.handlers.onProgress('grounding_check')
      s.handlers.onToken('The fee is ')
      s.handlers.onToken('**0.55%**.')
      s.handlers.onGrounded(true)
      s.handlers.onTrace('abc123')
    })
    await s.resolve()
    expect(screen.queryByText('Verifying against sources')).not.toBeInTheDocument()
    expect(screen.getByText('0.55%').tagName).toBe('STRONG')
    const saved = loadConversations()[0].messages
    expect(saved[1]).toMatchObject({ role: 'assistant', content: 'The fee is **0.55%**.', grounded: true, traceId: 'abc123' })
  })

  it('keeps the user question and shows an error with Retry when the stream fails', async () => {
    const s = controlledStream()
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'What is the fee?{Enter}')
    act(() => s.handlers.onToken('partial answ'))
    await s.reject(new StreamError('boom'))
    const log = screen.getByRole('log')
    expect(within(log).getByText('What is the fee?')).toBeInTheDocument()
    expect(within(log).getByText(ERROR_MESSAGE)).toBeInTheDocument()
    expect(within(log).queryByText(/partial answ/)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /retry/i })).toBeInTheDocument()
    const saved = loadConversations()[0].messages
    expect(saved).toHaveLength(2)
    expect(saved[1]).toMatchObject({ role: 'assistant', content: ERROR_MESSAGE, error: true })
  })

  it('Retry re-sends the same question', async () => {
    render(<App />)
    const box = screen.getByRole('textbox', { name: /message/i })
    // A successful first turn, so history is non-empty.
    mockStream.mockImplementationOnce(async (_q, _h, h) => {
      h.onToken('Ten percent.')
    })
    await userEvent.type(box, 'First question{Enter}')
    await screen.findByText('Ten percent.')

    const failing = controlledStream()
    await userEvent.type(box, 'Second question{Enter}')
    await failing.reject(new StreamError('boom'))

    const retry = controlledStream()
    await userEvent.click(screen.getByRole('button', { name: /retry/i }))
    expect(screen.queryByText(ERROR_MESSAGE)).not.toBeInTheDocument()
    expect(screen.getByText('Second question')).toBeInTheDocument()
    const [question, history] = mockStream.mock.calls.at(-1)!
    expect(question).toBe('Second question')
    expect(history).toEqual([
      { role: 'human', content: 'First question' },
      { role: 'ai', content: 'Ten percent.' },
    ])
    act(() => retry.handlers.onToken('Now it works.'))
    await retry.resolve()
    expect(screen.getByText('Now it works.')).toBeInTheDocument()
    const saved = loadConversations()[0].messages
    expect(saved.map((m) => m.content)).toEqual([
      'First question',
      'Ten percent.',
      'Second question',
      'Now it works.',
    ])
  })

  it('renders a finished answer with its confidence and source cards', async () => {
    const s = controlledStream()
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'What is the fee?{Enter}')
    act(() => {
      s.handlers.onCitations([
        {
          source_doc: 'notice',
          title: 'FY 2026 Fee Notice',
          url: 'https://www.sba.gov/fees',
          effective_date: '2025-10-01',
          program: '7a',
          heading_path: '',
          chunk_text: 'The annual service fee is 0.55%.',
        },
      ])
      s.handlers.onToken('The fee is 0.55%.')
    })
    // While streaming: plain markdown only, no cards yet.
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
    act(() => {
      s.handlers.onGrounded(true)
      s.handlers.onConfidence({ tier: 'strong', label: 'Strong match', reasons: ['Verified'] })
    })
    await s.resolve()
    expect(screen.getByText('Strong match')).toBeInTheDocument()
    expect(screen.getByRole('article', { name: /FY 2026 Fee Notice/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy answer' })).toBeInTheDocument()
  })

  it('shows a decline card whose suggestions send a new question', async () => {
    const s = controlledStream()
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), EXAMPLE_QUESTIONS[1] + '{Enter}')
    act(() => {
      s.handlers.onToken("I couldn't find that.")
      s.handlers.onGrounded(false)
    })
    await s.resolve()
    expect(screen.getByRole('heading', { name: 'Not covered in these documents' })).toBeInTheDocument()
    expect(screen.queryByText("I couldn't find that.")).not.toBeInTheDocument()

    mockStream.mockResolvedValueOnce(undefined)
    await userEvent.click(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[2] }))
    expect(mockStream).toHaveBeenLastCalledWith(
      EXAMPLE_QUESTIONS[2],
      expect.any(Array),
      expect.any(Object),
      expect.any(AbortSignal),
    )
  })

  it('renders saved assistant messages with malformed citations and confidence', async () => {
    localStorage.setItem(
      'sba-chat:v1',
      JSON.stringify([
        {
          id: 'c1',
          title: 'Old chat',
          createdAt: 1,
          updatedAt: 1,
          messages: [
            { id: 'u', role: 'user', content: 'Old question' },
            { id: 'a', role: 'assistant', content: 'Old answer', citations: { bad: true }, confidence: 'high' },
          ],
        },
      ]),
    )
    render(<App />)
    await userEvent.click(within(screen.getByRole('navigation', { name: /chats/i })).getByText('Old chat'))
    expect(screen.getByText('Old answer')).toBeInTheDocument()
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
  })

  it('New chat creates a conversation titled from its first question', async () => {
    mockStream.mockResolvedValue(undefined)
    render(<App />)
    const sidebar = screen.getByRole('navigation', { name: /chats/i })
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'How are fees set?{Enter}')
    expect(await within(sidebar).findByText('How are fees set?')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /new chat/i }))
    expect(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[0] })).toBeInTheDocument()
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'What is affiliation?{Enter}')
    expect(await within(sidebar).findByText('What is affiliation?')).toBeInTheDocument()
    expect(loadConversations().map((c) => c.title).sort()).toEqual(['How are fees set?', 'What is affiliation?'])
  })

  it('composer blocks input over 2000 characters', async () => {
    render(<App />)
    const box = screen.getByRole('textbox', { name: /message/i }) as HTMLTextAreaElement
    fireEvent.change(box, { target: { value: 'a'.repeat(2100) } })
    expect(box.value).toHaveLength(2000)
    expect(screen.getByText(/2,000 character limit/i)).toBeInTheDocument()
  })

  it('loads with corrupt saved data and says the chats were set aside', async () => {
    localStorage.setItem('sba-chat:v1', '{not json')
    render(<App />)
    expect(screen.getByRole('button', { name: /new chat/i })).toBeInTheDocument()
    expect(screen.getByText("Some saved chats couldn't be read and were set aside.")).toBeInTheDocument()
    expect(localStorage.getItem('sba-chat:corrupt')).toBe('{not json')
  })

  it('shows a notice when the chat cannot be saved', async () => {
    mockStream.mockResolvedValue(undefined)
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError')
    })
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'Hi{Enter}')
    expect(await screen.findByText(/couldn't save this chat/i)).toBeInTheDocument()
  })

  async function answered() {
    const s = controlledStream()
    render(<App />)
    await userEvent.type(screen.getByRole('textbox', { name: /message/i }), 'What is the fee?{Enter}')
    act(() => {
      s.handlers.onToken('The fee is 0.55%.')
      s.handlers.onGrounded(true)
      s.handlers.onTrace('tr1')
    })
    await s.resolve()
  }

  it('persists and sends feedback; a failed send keeps the selection', async () => {
    vi.mocked(sendFeedback).mockRejectedValueOnce(new Error('down'))
    await answered()
    await userEvent.click(screen.getByRole('button', { name: 'Helpful' }))
    expect(sendFeedback).toHaveBeenCalledWith('tr1', 1, undefined, undefined)
    await waitFor(() => expect(console.error).toHaveBeenCalled())
    expect(screen.getByRole('button', { name: 'Helpful' })).toHaveAttribute('aria-pressed', 'true')
    expect(loadConversations()[0].messages[1].feedback).toEqual({ value: 1 })
  })

  it('Missing detail prefills the composer; program chips re-ask in the same chat', async () => {
    await answered()
    await userEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await userEvent.click(screen.getByRole('button', { name: 'Missing detail' }))
    expect(screen.getByRole('textbox', { name: /message/i })).toHaveValue('What is the fee?')
    await userEvent.click(screen.getByRole('button', { name: 'Wrong loan program' }))
    mockStream.mockResolvedValueOnce(undefined)
    await userEvent.click(screen.getByRole('button', { name: '504' }))
    expect(mockStream).toHaveBeenLastCalledWith(
      'What is the fee? (for 504)',
      expect.any(Array),
      expect.any(Object),
      expect.any(AbortSignal),
    )
  })
})
