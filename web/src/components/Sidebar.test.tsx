import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { Conversation } from '../lib/types'
import Sidebar from './Sidebar'

const NOW = new Date(2026, 10, 30, 12).getTime()
const DAY = 24 * 60 * 60 * 1000

const conv = (id: string, title: string, updatedAt: number): Conversation => ({
  id,
  title,
  createdAt: updatedAt,
  updatedAt,
  messages: [],
})

const conversations = [
  conv('a', 'Equity injection', NOW - 1000),
  conv('b', '7(a) fees', NOW - 3 * DAY),
  conv('c', 'Affiliation rules', NOW - 30 * DAY),
]

function setup() {
  const props = {
    conversations,
    activeId: 'a',
    now: NOW,
    open: true,
    onClose: vi.fn(),
    onNewChat: vi.fn(),
    onSelect: vi.fn(),
    onRename: vi.fn(),
    onRemove: vi.fn(),
    onClearAll: vi.fn(),
    onAbout: vi.fn(),
  }
  render(<Sidebar {...props} />)
  return props
}

describe('Sidebar', () => {
  it('sidebar groups chats by date, renames and deletes', async () => {
    const props = setup()
    const groups = screen.getAllByRole('group')
    expect(groups.map((g) => g.getAttribute('aria-label'))).toEqual(['Today', 'Last 7 days', 'Older'])
    expect(within(groups[0]).getByText('Equity injection')).toBeInTheDocument()
    expect(within(groups[1]).getByText('7(a) fees')).toBeInTheDocument()
    expect(within(groups[2]).getByText('Affiliation rules')).toBeInTheDocument()

    await userEvent.click(screen.getByText('7(a) fees'))
    expect(props.onSelect).toHaveBeenCalledWith('b')

    await userEvent.click(screen.getByRole('button', { name: 'Rename Equity injection' }))
    const input = screen.getByRole('textbox', { name: /chat title/i })
    await userEvent.clear(input)
    await userEvent.type(input, 'Equity rules{Enter}')
    expect(props.onRename).toHaveBeenCalledWith('a', 'Equity rules')

    await userEvent.click(screen.getByRole('button', { name: 'Delete Affiliation rules' }))
    expect(props.onRemove).toHaveBeenCalledWith('c')
  })

  it('Escape cancels a rename and a blank title is ignored', async () => {
    const props = setup()
    await userEvent.click(screen.getByRole('button', { name: 'Rename 7(a) fees' }))
    await userEvent.type(screen.getByRole('textbox', { name: /chat title/i }), ' more{Escape}')
    expect(props.onRename).not.toHaveBeenCalled()
    await userEvent.click(screen.getByRole('button', { name: 'Rename 7(a) fees' }))
    const input = screen.getByRole('textbox', { name: /chat title/i })
    await userEvent.clear(input)
    await userEvent.type(input, '   {Enter}')
    expect(props.onRename).not.toHaveBeenCalled()
  })

  it('Clear all asks for confirmation', async () => {
    const props = setup()
    await userEvent.click(screen.getByRole('button', { name: /clear all/i }))
    const dialog = screen.getByRole('alertdialog')
    expect(within(dialog).getByText(/delete all chats/i)).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: /cancel/i }))
    expect(props.onClearAll).not.toHaveBeenCalled()
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /clear all/i }))
    await userEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: /delete all/i }))
    expect(props.onClearAll).toHaveBeenCalledTimes(1)
  })
})
