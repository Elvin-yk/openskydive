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

// An NSControl may be ignored in the AX tree. Query the exposed element,
// which can be the cell even when the button is the target/action sender.
static id attribute(id element, NSString *name) {
    return [element accessibilityAttributeValue:name];
}

static id checkboxElement(NSButton *button) {
    id exposed = NSAccessibilityUnignoredDescendant(button);
    for (id candidate in @[exposed ?: button, button, button.cell]) {
        id role = attribute(candidate, NSAccessibilityRoleAttribute);
        NSLog(@"Checking %@ role %@", NSStringFromClass([candidate class]), role);
        if ([role isEqual:NSAccessibilityCheckBoxRole]) return candidate;
    }
    return nil;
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
        check(!window.visible, "offscreen setup");
        id box = checkboxElement(choice);
        check(box != nil, "role");
        id initial = attribute(box, NSAccessibilityValueAttribute);
        check([attribute(box, NSAccessibilityEnabledAttribute) boolValue] && initial && ![initial boolValue], "baseline");
        check([[box accessibilityActionNames] containsObject:NSAccessibilityPressAction], "press capability");
        [box accessibilityPerformAction:NSAccessibilityPressAction];
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:1];
        while (!listener.activations && deadline.timeIntervalSinceNow > 0) {
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.01]];
        }
        check(listener.activations == 1 && choice.state == NSControlStateValueOn, "notification");
        check([attribute(box, NSAccessibilityValueAttribute) boolValue], "readback");
        choice.enabled = NO;
        id enabled = attribute(box, NSAccessibilityEnabledAttribute);
        check(enabled && ![enabled boolValue], "disabled state");

        NSTextView *first = [[NSTextView alloc] initWithFrame:NSMakeRect(20, 110, 320, 40)];
        NSTextView *second = [[NSTextView alloc] initWithFrame:NSMakeRect(20, 40, 320, 40)];
        [window.contentView addSubview:first];
        [window.contentView addSubview:second];
        check([window makeFirstResponder:first] && window.firstResponder == first, "initial responder");
        first.string = @"AB文字😀Z";
        first.selectedRange = NSMakeRange(4, 2);
        NSValue *selection = attribute(first, NSAccessibilitySelectedTextRangeAttribute);
        check(selection && NSEqualRanges(selection.rangeValue, NSMakeRange(4, 2)), "UTF-16 range");
        check([window makeFirstResponder:second] && window.firstResponder == second, "new responder");
        check(!window.visible && listener.activations == 1 && !second.string.length, "isolation");
        [window close];
        puts("Passed local AppKit checkbox, disabled state, selection and first responder checks.");
    }
    return 0;
}
