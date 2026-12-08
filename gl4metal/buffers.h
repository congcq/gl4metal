//
// buffers.h
// gl4metal
//
// Created by congcq on 17.10.26.
//

#ifndef BUFFERS_H
#define BUFFERS_H

#import "gl4metal.h"

void pruneCompletedBufferUses(void);
void reportBufferUploadStats(void);
void markBufferMayBeGPUWritten(GLuint buf_id);
void markBufferRangeUsed(GLuint buf_id, NSUInteger offset, NSUInteger length);
void markBufferUsedConservatively(GLuint buf_id);
void waitForBufferGPUUse(GLuint buf_id);

#endif /* BUFFERS_H */
