/* Batch reader for the reserved split. No answer, support line or task
 * identifier reaches the C program. */
#include "../../memory/facts.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    char buf[8192];
    while (fgets(buf,sizeof(buf),stdin)) {
        char *end = strchr(buf,'\n'), *story = strchr(buf,'\t');
        assert(end && !end[1] && story && !strchr(story+1,'\t'));
        *end = *story++ = 0;
        fact_source input = {story,0};
        fact_result r;
        fact_check(buf,&input,1,1,&r);
        assert(*r.text && !strpbrk(r.text,"\t\n"));
        printf("%s\t%u\t%s\n",fact_reason_name(r.reason),r.sources,r.text);
    }
    return ferror(stdin) || fflush(stdout);
}
