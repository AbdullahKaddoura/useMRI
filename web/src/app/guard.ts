/** `begin()` returns a check that stays true until another request starts or `cancel()` is called. */
export function createGuard() {
  let latest = 0
  return {
    begin() {
      const mine = ++latest
      return () => mine === latest
    },
    cancel() {
      latest++
    },
  }
}
