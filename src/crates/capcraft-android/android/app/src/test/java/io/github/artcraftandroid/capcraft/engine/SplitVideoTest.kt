// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

package io.github.artcraftandroid.capcraft.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class SplitVideoTest {
    private fun seconds(vararg at: Int) = at.map { it * 1_000_000L }

    @Test
    fun `parts end on the last keyframe that fits`() {
        val keys = (0L..70L step 2).map { it * 1_000_000 }
        assertEquals(seconds(0, 30, 60), partStarts(keys, 71_000_000, 30_000_000))
        assertEquals(seconds(0, 6, 12), partStarts(seconds(0, 3, 6, 9, 12, 15), 16_000_000, 7_000_000))
    }

    @Test
    fun `a video that fits stays whole`() {
        assertEquals(seconds(0), partStarts(seconds(0, 2, 4), 5_000_000, 30_000_000))
        assertEquals(seconds(0), partStarts(emptyList(), 5_000_000, 30_000_000))
    }

    @Test
    fun `a long stretch without keyframes runs to the next one`() {
        assertEquals(seconds(0, 50), partStarts(seconds(0, 50), 60_000_000, 30_000_000))
        assertEquals(seconds(0), partStarts(seconds(0), 60_000_000, 30_000_000))
    }
}
