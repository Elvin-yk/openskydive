// Exercise AppKit accessibility on our own unordered window. No global
// input, UI scripting, screen capture or permission requests are involved.
#import <Cocoa/Cocoa.h>

@interface Listener : NSObject
@property(nonatomic) NSInteger activations;
- (void)changed:(id)sender;
@end

@implementation Listener
- (void)changed:(id)sender {
    self.activations++;
}
@end

static void check(BOOL ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "AppKit fixture failed at %s\n", message);
        exit(1);
    }
}

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 400, 240)
                                                      styleMask:NSWindowStyleMaskTitled
                                                        backing:NSBackingStoreBuffered
                                                          defer:YES];
        window.releasedWhenClosed = NO;
        Listener *listener = [[Listener alloc] init];
        NSButton *choice = [NSButton checkboxWithTitle:@"Reminder"
                                                target:listener action:@selector(changed:)];
        choice.frame = NSMakeRect(20, 180, 180, 32);
        [window.contentView addSubview:choice];
        check(!window.visible && [choice.accessibilityRole isEqual:NSAccessibilityCheckBoxRole], "role");
        check(choice.accessibilityEnabled && ![choice.accessibilityValue boolValue], "baseline");
        check([choice accessibilityPerformPress], "accessibility press");
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:1];
        while (!listener.activations && deadline.timeIntervalSinceNow > 0) {
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.01]];
        }
        check(listener.activations == 1 && choice.state == NSControlStateValueOn, "notification");
        check([choice.accessibilityValue boolValue], "readback");
        choice.enabled = NO;
        check(!choice.accessibilityEnabled, "disabled state");

        NSTextView *first = [[NSTextView alloc] initWithFrame:NSMakeRect(20, 110, 320, 40)];
        NSTextView *second = [[NSTextView alloc] initWithFrame:NSMakeRect(20, 40, 320, 40)];
        [window.contentView addSubview:first];
        [window.contentView addSubview:second];
        check([window makeFirstResponder:first] && window.firstResponder == first, "initial responder");
        first.string = @"AB文字😀Z";
        first.selectedRange = NSMakeRange(4, 2);
        check(NSEqualRanges(first.accessibilitySelectedTextRange, first.selectedRange), "UTF-16 range");
        check([window makeFirstResponder:second] && window.firstResponder == second, "new responder");
        check(!window.visible && listener.activations == 1 && !second.string.length, "isolation");
        [window close];
        puts("Passed local AppKit checkbox, disabled state, selection and first responder checks.");
    }
    return 0;
}
