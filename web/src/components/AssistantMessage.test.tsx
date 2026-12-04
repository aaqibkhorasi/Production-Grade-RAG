import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { EXAMPLE_QUESTIONS } from '../copy'
import type { Citation, Message } from '../lib/types'
import AssistantMessage from './AssistantMessage'

const citation: Citation = {
  source_doc: 'sop',
  title: 'SOP 50 10 8.1',
  url: 'https://www.sba.gov/sop-50-10-8',
  effective_date: '2026-10-01',
  program: '7a',
  heading_path: 'Chapter 2 > Equity Injection',
  chunk_text: 'Chapter 2 > Equity Injection\n\nA start-up business must inject at least 10% of total project costs.',
}

const answer: Message = {
  id: 'a1',
  role: 'assistant',
  content: 'The minimum equity injection is **10%**.',
  grounded: true,
  citations: [citation],
  confidence: {
    tier: 'strong',
    label: 'Strong match',
    reasons: ['All claims verified against sources', 'Top source is highly relevant'],
  },
}

describe('AssistantMessage', () => {
  it("renders a decline as the 'Not covered' card, not as an answer", async () => {
    const onReask = vi.fn()
    const decline: Message = {
      id: 'd1',
      role: 'assistant',
      content: "I couldn't find this in the documents.",
      grounded: false,
      citations: [citation],
      confidence: { tier: 'not_covered', label: 'Not covered', reasons: [] },
    }
    render(<AssistantMessage message={decline} question={EXAMPLE_QUESTIONS[0]} onReask={onReask} />)

    expect(screen.getByRole('heading', { name: 'Not covered in these documents' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: /View official source/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /copy/i })).not.toBeInTheDocument()
    // The asked question is skipped; the next two examples are offered.
    expect(screen.queryByRole('button', { name: EXAMPLE_QUESTIONS[0] })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[1] })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[2] })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: EXAMPLE_QUESTIONS[3] })).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: EXAMPLE_QUESTIONS[2] }))
    expect(onReask).toHaveBeenCalledWith(EXAMPLE_QUESTIONS[2])
  })

  it("renders the confidence label and reveals reasons on 'why?'", async () => {
    render(<AssistantMessage message={answer} />)
    expect(screen.getByText('Strong match')).toBeInTheDocument()
    expect(screen.queryByText('Top source is highly relevant')).not.toBeInTheDocument()

    const why = screen.getByRole('button', { name: 'why?' })
    expect(why).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(why)
    expect(why).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('All claims verified against sources')).toBeInTheDocument()
    expect(screen.getByText('Top source is highly relevant')).toBeInTheDocument()

    await userEvent.click(why)
    expect(screen.queryByText('Top source is highly relevant')).not.toBeInTheDocument()
  })

  it('colours the badge green for strong/verified and amber for check_sources', () => {
    const { rerender } = render(<AssistantMessage message={answer} />)
    expect(screen.getByTestId('confidence-badge')).toHaveAttribute('data-tone', 'green')
    rerender(
      <AssistantMessage message={{ ...answer, confidence: { tier: 'verified', label: 'Verified', reasons: [] } }} />,
    )
    expect(screen.getByTestId('confidence-badge')).toHaveAttribute('data-tone', 'green')
    rerender(
      <AssistantMessage
        message={{ ...answer, confidence: { tier: 'check_sources', label: 'Check the sources', reasons: ['x'] } }}
      />,
    )
    expect(screen.getByTestId('confidence-badge')).toHaveAttribute('data-tone', 'amber')
  })

  it('shows the source title, section, effective date and an excerpt without the heading line', async () => {
    render(<AssistantMessage message={answer} />)
    const card = screen.getByRole('article', { name: /SOP 50 10 8.1/ })
    expect(within(card).getByText('1')).toBeInTheDocument()
    expect(within(card).getByText('Chapter 2 > Equity Injection')).toBeInTheDocument()
    expect(within(card).getByText('Effective 2026-10-01')).toBeInTheDocument()
    const excerpt = within(card).getByTestId('source-excerpt')
    expect(excerpt).toHaveTextContent(/^A start-up business must inject at least 10% of total project costs\.$/)
    expect(excerpt).toHaveClass('line-clamp-2')

    await userEvent.click(within(card).getByRole('button', { name: 'Show more' }))
    expect(excerpt).not.toHaveClass('line-clamp-2')
    expect(within(card).getByRole('button', { name: 'Show less' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('hides the section path when heading_path is empty', () => {
    const plain = { ...citation, heading_path: '', chunk_text: 'Body text only.' }
    render(<AssistantMessage message={{ ...answer, citations: [plain] }} />)
    const card = screen.getByRole('article', { name: /SOP 50 10 8.1/ })
    expect(within(card).queryByTestId('source-section')).not.toBeInTheDocument()
    expect(within(card).getByTestId('source-excerpt')).toHaveTextContent(/^Body text only\.$/)
  })

  it('keeps the first line of the excerpt when it is not the heading path', () => {
    const other = { ...citation, chunk_text: 'Different first line\n\nRest.' }
    render(<AssistantMessage message={{ ...answer, citations: [other] }} />)
    expect(screen.getByTestId('source-excerpt')).toHaveTextContent('Different first line')
  })

  it('source card links to the official URL in a new tab', () => {
    render(<AssistantMessage message={answer} />)
    const link = screen.getByRole('link', { name: /View official source/ })
    expect(link).toHaveAttribute('href', citation.url)
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('copy button writes the answer to the clipboard', async () => {
    const user = userEvent.setup()
    const writeText = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue(undefined)
    render(<AssistantMessage message={answer} />)
    await user.click(screen.getByRole('button', { name: 'Copy answer' }))
    expect(writeText).toHaveBeenCalledWith(answer.content)
    expect(await screen.findByRole('button', { name: 'Copied' })).toBeInTheDocument()
  })

  it('renders malformed saved data without crashing', () => {
    const broken = {
      ...answer,
      citations: 'nope',
      confidence: { tier: 'strong', label: 5, reasons: 'x' },
    } as unknown as Message
    render(<AssistantMessage message={broken} />)
    expect(screen.getByText(/minimum equity injection/)).toBeInTheDocument()
    expect(screen.queryByTestId('confidence-badge')).not.toBeInTheDocument()
    expect(screen.queryByRole('article')).not.toBeInTheDocument()
  })

  it('skips citation entries that are not objects and tolerates missing fields', () => {
    const broken = {
      ...answer,
      citations: [null, 'x', { title: 'Partial doc' }],
    } as unknown as Message
    render(<AssistantMessage message={broken} />)
    expect(screen.getAllByRole('article')).toHaveLength(1)
    expect(screen.getByRole('article', { name: /Partial doc/ })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: /View official source/ })).not.toBeInTheDocument()
  })

  it('treats a confidence with non-array reasons as absent', () => {
    const broken = { ...answer, confidence: { tier: 'strong', label: 'Strong match', reasons: null } } as unknown as Message
    render(<AssistantMessage message={broken} />)
    expect(screen.queryByText('Strong match')).not.toBeInTheDocument()
  })
})
